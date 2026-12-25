"""Pure-PyTorch references for quantization, GLU, and QK-RMSNorm-RoPE ops."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

_E4M3 = torch.float8_e4m3fn
_INV_448 = torch.tensor(1.0 / 448.0, dtype=torch.float32)
_MIN_GROUP_SCALE = 1.00000001e-30
_E8M0_ONE = 127
_E8M0_MAX = 254
_E8M0_NAN = 255
_AMAX_MIN_BF16 = torch.tensor(0x2B8D0000, dtype=torch.int32).view(torch.float32)
_AMAX_MIN_F32 = torch.tensor(0x2B8CBCCC, dtype=torch.int32).view(torch.float32)
_MIN_GROUP_SCALE_F32 = torch.tensor(0x0DA24260, dtype=torch.int32).view(torch.float32)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _pad128(a: int) -> int:
    return _cdiv(a, 128) * 128


def _swizzle_128x4_atoms(scales: Tensor, rows: int, blocks: int) -> Tensor:
    """Pack 2D (rows, blocks) scales into NVIDIA 128x4 (ceil(rows/128), ceil(blocks/4), 32, 16)."""
    rm = _cdiv(rows, 128)
    kb = _cdiv(blocks, 4)
    padded = torch.zeros((rm * 128, kb * 4), dtype=scales.dtype, device=scales.device)
    padded[:rows, :blocks] = scales
    # (rm, 4=r_group, 32=r_in, kb, 4=c_in) -> (rm, kb, 32=r_in, 4=r_group, 4=c_in)
    return padded.reshape(rm, 4, 32, kb, 4).permute(0, 3, 2, 1, 4).contiguous().reshape(rm, kb, 32, 16)


def _e8m0_ceil_from_quotient(q: Tensor) -> Tensor:
    """Match `hw_base/fp8.zig::e8m0Of` exactly."""
    bits = q.to(torch.float32).view(torch.int32) & 0x7FFFFFFF
    exp_up = torch.clamp((bits + 0x007FFFFF) >> 23, max=_E8M0_MAX)
    byte = torch.where(bits <= 0x00400000, torch.zeros_like(exp_up), exp_up)
    byte = torch.where(bits == 0, torch.full_like(byte, _E8M0_ONE), byte)
    byte = torch.where(bits >= 0x7F800000, torch.full_like(byte, _E8M0_NAN), byte)
    return byte.to(torch.uint8)


def _e8m0_ceil_from_amax(amax: Tensor) -> Tensor:
    """Match `hw_base/fp8_pack.zig::e8m0Of` exactly."""
    inv_448 = torch.tensor(0x3B124925, dtype=torch.int32).view(torch.float32).to(amax.device)
    prod = amax.to(torch.float32) * inv_448
    bits = prod.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    round_up = ((bits & 0x007FFFFF) != 0).to(torch.int32)
    byte = torch.clamp(exp + round_up, max=_E8M0_MAX)
    byte = torch.where(amax == 0, torch.full_like(byte, _E8M0_ONE), byte)
    return byte.to(torch.uint8)


def _e8m0_factor_f32(byte: Tensor) -> Tensor:
    """Return 2^(127 - byte) in float32 matching `e8m0ToF32(254 - byte)`."""
    b = byte.to(torch.int32)
    inv_b = torch.where(b == _E8M0_NAN, torch.full_like(b, _E8M0_NAN), _E8M0_MAX - b)
    bits = torch.where(inv_b == 0, torch.full_like(inv_b, 0x00400000), inv_b << 23)
    bits = torch.where(inv_b == _E8M0_NAN, torch.full_like(inv_b, 0x7FFFFFFF), bits)
    return bits.view(torch.float32)


def _pack_mxfp8_row(x: Tensor) -> tuple[Tensor, Tensor]:
    """Pack 2D (rows, cols) tensor into rowwise MXFP8 codes (rows, pad128(cols)) and swizzled scales."""
    rows, cols = x.shape
    cw = _pad128(cols)
    x_pad = torch.zeros((rows, cw), dtype=torch.float32, device=x.device)
    x_pad[:, :cols] = x.to(torch.float32)
    blocks = cw // 32
    x_blk = x_pad.reshape(rows, blocks, 32)
    amax = x_blk.abs().amax(dim=-1)
    scales_u8 = _e8m0_ceil_from_amax(amax)
    factor = _e8m0_factor_f32(scales_u8).unsqueeze(-1)
    q = (x_blk * factor).to(_E4M3).reshape(rows, cw)
    # Pad atom rows with E8M0(0) = 127.
    rm = _cdiv(rows, 128)
    kb = _cdiv(blocks, 4)
    padded_s = torch.full((rm * 128, kb * 4), _E8M0_ONE, dtype=torch.uint8, device=x.device)
    padded_s[:rows, :blocks] = scales_u8
    s_swz = padded_s.reshape(rm, 4, 32, kb, 4).permute(0, 3, 2, 1, 4).contiguous().reshape(rm, kb, 32, 16)
    return q, s_swz


def _pack_mxfp8_col(x: Tensor) -> tuple[Tensor, Tensor]:
    """Pack 2D (rows, cols) tensor into columnwise MXFP8 codes (rows, pad128(cols)) and swizzled scales."""
    rows, cols = x.shape
    cw = _pad128(cols)
    pr = _pad128(rows)
    x_pad = torch.zeros((pr, cw), dtype=torch.float32, device=x.device)
    x_pad[:rows, :cols] = x.to(torch.float32)
    row_blocks = pr // 32
    x_blk = x_pad.reshape(row_blocks, 32, cw)
    amax = x_blk.abs().amax(dim=1)  # (row_blocks, cw)
    scales_u8 = _e8m0_ceil_from_amax(amax)
    factor = _e8m0_factor_f32(scales_u8).unsqueeze(1)
    q = (x_blk * factor).to(_E4M3).reshape(pr, cw)[:rows, :]
    # Columnwise scale atom layout in `fp8_pack.zig::ColumnQuantizer`:
    # atom = (row_block // 4) * (cw // 128) + (column // 128) -> outer shape (rm, cm, 32, 16),
    # with atomOffset(atom, column, row_block): row = col_in (0..31), col = col_group * 4 + rb_in.
    rm = pr // 128
    cm = cw // 128
    s_swz = (
        scales_u8.reshape(rm, 4, cm, 4, 32)
        .permute(0, 2, 4, 3, 1)
        .contiguous()
        .reshape(rm, cm, 32, 16)
    )
    return q, s_swz


def _quantize_fp8_b128_swizzled(x: Tensor, is_e8m0: bool) -> tuple[Tensor, Tensor]:
    rows, cols = x.shape
    x_f32 = x.to(torch.float32)
    b128 = cols // 128
    x_blk = x_f32.reshape(rows, b128, 128)
    amax = x_blk.abs().amax(dim=-1)
    if is_e8m0:
        scales = _e8m0_ceil_from_amax(amax)
        factor = _e8m0_factor_f32(scales).unsqueeze(-1)
        q = (x_blk * factor).to(_E4M3).reshape(rows, cols)
        rm = _cdiv(rows, 128)
        kb = _cdiv(b128, 4)
        padded_s = torch.full((rm * 128, kb * 4), _E8M0_ONE, dtype=torch.uint8, device=x.device)
        padded_s[:rows, :b128] = scales
        s_swz = padded_s.reshape(rm, 4, 32, kb, 4).permute(0, 3, 2, 1, 4).contiguous().reshape(rm, kb, 32, 16)
        return q, s_swz
    inv_448 = torch.tensor(0x3B124925, dtype=torch.int32).view(torch.float32).to(x.device)
    min_s = _MIN_GROUP_SCALE_F32.to(x.device)
    scales = torch.maximum(amax * inv_448, min_s)
    q = (x_blk / scales.unsqueeze(-1)).to(_E4M3).reshape(rows, cols)
    rm = _cdiv(rows, 128)
    kb = _cdiv(b128, 4)
    padded_s = torch.full((rm * 128, kb * 4), float(min_s.item()), dtype=torch.float32, device=x.device)
    padded_s[:rows, :b128] = scales
    s_swz = padded_s.reshape(rm, 4, 32, kb, 4).permute(0, 3, 2, 1, 4).contiguous().reshape(rm, kb, 32, 16)
    return q, s_swz


def ref_qk_rms_norm_rope(
    z: Tensor,
    qk_scales: Tensor,
    rope: Tensor,
    eps: float,
    head_dim: int,
) -> dict[str, Tensor]:
    """Reference for `qk_rms_norm_rope` matching `zig/kernels/quant/qk_rms_norm_rope.zig`."""
    orig_shape = z.shape
    z_cols = orig_shape[-1]
    attn_dim = z_cols // 3
    n_heads = attn_dim // head_dim
    rows = z.numel() // z_cols

    z_2d = z.reshape(rows, 3, n_heads, head_dim)
    q = z_2d[:, 0, :, :].to(torch.float32)
    k = z_2d[:, 1, :, :].to(torch.float32)
    v = z_2d[:, 2, :, :].reshape(rows, attn_dim)

    scales = qk_scales.to(torch.float32).reshape(1, n_heads, 1)
    rope_width = rope.numel() // rows
    rope_pairs = rope.reshape(rows, rope_width // 2, 2).to(torch.float32)
    cos = rope_pairs[:, :, 0].unsqueeze(1)  # (rows, 1, rope_width//2)
    sin = rope_pairs[:, :, 1].unsqueeze(1)

    def norm_and_rope(t: Tensor) -> Tensor:
        sq = (t * t).to(torch.bfloat16).to(torch.float32)
        mean = sq.sum(dim=-1, keepdim=True) * (1.0 / float(head_dim))
        root = torch.rsqrt(mean + float(eps))
        coeff = (scales * root).to(torch.bfloat16).to(torch.float32)
        y = (t * coeff).to(torch.bfloat16).to(torch.float32)
        if rope_width > 0:
            y_even = y[:, :, 0:rope_width:2]
            y_odd = y[:, :, 1:rope_width:2]
            r_even = (y_even * cos - y_odd * sin).to(torch.bfloat16).to(torch.float32)
            r_odd = (y_even * sin + y_odd * cos).to(torch.bfloat16).to(torch.float32)
            y = y.clone()
            y[:, :, 0:rope_width:2] = r_even
            y[:, :, 1:rope_width:2] = r_odd
        return y.to(torch.bfloat16).reshape(rows, attn_dim)

    q_out = norm_and_rope(q).reshape(*orig_shape[:-1], attn_dim)
    k_out = norm_and_rope(k)
    kv_out = torch.cat([k_out, v.to(torch.bfloat16)], dim=-1).reshape(*orig_shape[:-1], 2 * attn_dim)
    return {"q_out": q_out, "kv_out": kv_out}


def ref_quantize_fp8(
    x: Tensor,
    granularity: int,
    scale_layout: int,
    static_scale: Tensor | None,
    *,
    out_specs: dict[str, dict] | None = None,
) -> dict[str, Tensor]:
    """Reference for `quantize_fp8`."""
    scale_et = "f32"
    if out_specs and "scale_out" in out_specs and out_specs["scale_out"].get("element_type"):
        scale_et = out_specs["scale_out"]["element_type"]
    is_e8m0 = scale_et in ("e8m0", "u8")

    # 0=tensorwise, 1=rowwise, 2=block128, 3=tile128
    if granularity == 0:
        x_f32 = x.to(torch.float32)
        if static_scale is not None:
            sc = static_scale.to(torch.float32).reshape(())
            q = (x_f32 / sc).to(_E4M3)
            return {"q_out": q}
        amax = x_f32.abs().amax()
        quot = amax / 448.0
        sc = torch.where(quot == 0, torch.ones_like(quot), quot).reshape(1)
        q = (x_f32 / sc).to(_E4M3)
        return {"q_out": q, "scale_out": sc}

    if granularity == 1:
        orig_shape = x.shape
        width = orig_shape[-1]
        rows = x.numel() // width
        x_2d = x.reshape(rows, width).to(torch.float32)
        amax = x_2d.abs().amax(dim=-1, keepdim=True)
        inv_448 = torch.tensor(0x3B124925, dtype=torch.int32).view(torch.float32).to(x.device)
        amax_min = (_AMAX_MIN_BF16 if x.dtype == torch.bfloat16 else _AMAX_MIN_F32).to(x.device)
        sc = torch.maximum(amax, amax_min) * inv_448
        if x.dtype == torch.bfloat16:
            sc = sc.to(torch.bfloat16).to(torch.float32)
        q = (x_2d / sc).to(_E4M3).reshape(orig_shape)
        s_out = sc.reshape(*orig_shape[:-1], 1)
        return {"q_out": q, "scale_out": s_out}

    rows, width = x.shape
    if granularity == 2:
        if scale_layout == 1:
            q, s = _quantize_fp8_b128_swizzled(x, is_e8m0)
            return {"q_out": q, "scale_out": s}
        # linear col-major (rows, width//128)
        x_blk = x.to(torch.float32).reshape(rows, width // 128, 128)
        amax = x_blk.abs().amax(dim=-1)
        if is_e8m0:
            s_rowmajor = _e8m0_ceil_from_quotient(amax / 448.0)
            factor = _e8m0_factor_f32(s_rowmajor).unsqueeze(-1)
            q = (x_blk * factor).to(_E4M3).reshape(rows, width)
        else:
            quot = amax / 448.0
            s_rowmajor = torch.where(quot == 0, torch.ones_like(quot), quot)
            q = (x_blk / s_rowmajor.unsqueeze(-1)).to(_E4M3).reshape(rows, width)
        s_colmajor = s_rowmajor.transpose(0, 1).contiguous().transpose(0, 1)
        return {"q_out": q, "scale_out": s_colmajor}

    if granularity == 3:
        tr = _cdiv(rows, 128)
        tk = width // 128
        x_pad = torch.zeros((tr * 128, tk * 128), dtype=torch.float32, device=x.device)
        x_pad[:rows, :width] = x.to(torch.float32)
        tiles = x_pad.reshape(tr, 128, tk, 128).permute(0, 2, 1, 3)  # (tr, tk, 128, 128)
        amax = tiles.abs().amax(dim=(2, 3))
        if scale_layout == 1:
            if is_e8m0:
                s_base = _e8m0_ceil_from_amax(amax)
                factor = _e8m0_factor_f32(s_base).unsqueeze(-1).unsqueeze(-1)
                q = (tiles * factor).to(_E4M3).permute(0, 2, 1, 3).reshape(tr * 128, tk * 128)[:rows, :width]
            else:
                inv_448 = torch.tensor(0x3B124925, dtype=torch.int32).view(torch.float32).to(x.device)
                min_s = _MIN_GROUP_SCALE_F32.to(x.device)
                s_base = torch.maximum(amax * inv_448, min_s)
                q = (tiles / s_base.unsqueeze(-1).unsqueeze(-1)).to(_E4M3).permute(0, 2, 1, 3).reshape(tr * 128, tk * 128)[:rows, :width]
            sw = 4 * _cdiv(width, 512)
            s_out = torch.zeros((rows // 128, sw), dtype=s_base.dtype, device=x.device)
            s_out[:, :tk] = s_base[: rows // 128, :]
            return {"q_out": q, "scale_out": s_out}
        # linear
        if is_e8m0:
            s_out = _e8m0_ceil_from_quotient(amax / 448.0)
            factor = _e8m0_factor_f32(s_out).unsqueeze(-1).unsqueeze(-1)
            q = (tiles * factor).to(_E4M3).permute(0, 2, 1, 3).reshape(tr * 128, tk * 128)[:rows, :width]
        else:
            quot = amax / 448.0
            s_out = torch.where(quot == 0, torch.ones_like(quot), quot)
            q = (tiles / s_out.unsqueeze(-1).unsqueeze(-1)).to(_E4M3).permute(0, 2, 1, 3).reshape(tr * 128, tk * 128)[:rows, :width]
        return {"q_out": q, "scale_out": s_out}

    raise ValueError(f"Unsupported granularity: {granularity}")


def ref_quantize_mxfp8(x: Tensor, axis_mode: int) -> dict[str, Tensor]:
    """Reference for `quantize_mxfp8` (0=row, 1=col, 2=dual)."""
    if axis_mode == 0:
        if x.ndim == 3:
            b, rows, cols = x.shape
            qs, ss = [], []
            for i in range(b):
                q_i, s_i = _pack_mxfp8_row(x[i])
                pr = _pad128(rows)
                q_pad = torch.zeros((pr, q_i.shape[1]), dtype=_E4M3, device=x.device)
                q_pad[:rows, :] = q_i
                qs.append(q_pad)
                ss.append(s_i)
            return {"q_out": torch.stack(qs, dim=0), "scale_out": torch.stack(ss, dim=0)}
        q, s = _pack_mxfp8_row(x)
        return {"q_out": q, "scale_out": s}
    if axis_mode == 1:
        q, s = _pack_mxfp8_col(x)
        return {"q_out": q, "scale_out": s}
    if axis_mode == 2:
        qr, sr = _pack_mxfp8_row(x)
        qc, sc = _pack_mxfp8_col(x)
        return {"q_out": qr, "scale_out": sr, "col_q_out": qc, "col_scale_out": sc}
    raise ValueError(f"Unsupported axis_mode: {axis_mode}")


def _glu_forward_bf16(z: Tensor, activation: int, gate_first: bool, clamp_limit: float, hidden: int) -> Tensor:
    z_f32 = z.to(torch.float32)
    padded = z_f32.shape[1] // 2
    lo = z_f32[:, :hidden]
    hi = z_f32[:, padded : padded + hidden]
    gate, up = (lo, hi) if gate_first else (hi, lo)
    if math.isfinite(clamp_limit):
        gate = torch.clamp(gate, max=float(clamp_limit))
        up = torch.clamp(up, min=-float(clamp_limit), max=float(clamp_limit))
    if activation == 0:
        act = F.silu(gate).to(torch.bfloat16).to(torch.float32)
    elif activation == 1:
        act = F.gelu(gate, approximate="tanh").to(torch.bfloat16).to(torch.float32)
    else:
        raise ValueError(f"Unsupported GLU activation: {activation}")
    return (act * up).to(torch.bfloat16)


def ref_glu_quantize(
    z: Tensor,
    format: int,
    activation: int,
    gate_first: bool,
    clamp_limit: float,
    hidden: int,
) -> dict[str, Tensor]:
    """Reference for `glu_quantize` (0=mxfp8, 1=fp8_b128_e8m0, 2=fp8_b128_fp32, 3=fp8_rowwise)."""
    h_bf16 = _glu_forward_bf16(z, activation, gate_first, clamp_limit, hidden)
    if format == 0:
        q, s = _pack_mxfp8_row(h_bf16)
        return {"h_out": q, "h_scale_out": s}
    if format == 1:
        q, s = _quantize_fp8_b128_swizzled(h_bf16, is_e8m0=True)
        return {"h_out": q, "h_scale_out": s}
    if format == 2:
        q, s = _quantize_fp8_b128_swizzled(h_bf16, is_e8m0=False)
        return {"h_out": q, "h_scale_out": s}
    if format == 3:
        out = ref_quantize_fp8(h_bf16, granularity=1, scale_layout=0, static_scale=None)
        return {"h_out": out["q_out"], "h_scale_out": out["scale_out"]}
    raise ValueError(f"Unsupported GLU format: {format}")


def _glu_backward_f32(
    dh: Tensor,
    z: Tensor,
    activation: int,
    gate_first: bool,
    clamp_limit: float,
) -> tuple[Tensor, Tensor]:
    dh_f32 = dh.to(torch.float32)
    z_f32 = z.to(torch.float32)
    hidden = dh_f32.shape[1]
    lo = z_f32[:, :hidden]
    hi = z_f32[:, hidden:]
    gate_raw, up_raw = (lo, hi) if gate_first else (hi, lo)

    if activation == 0:
        if math.isfinite(clamp_limit):
            gate = torch.clamp(gate_raw, max=float(clamp_limit))
            up = torch.clamp(up_raw, min=-float(clamp_limit), max=float(clamp_limit))
        else:
            gate, up = gate_raw, up_raw
        sig = torch.sigmoid(gate)
        silu = gate * sig
        slope = silu * (1.0 - sig) + sig
        d_up = (dh_f32 * silu).to(torch.bfloat16)
        d_gate = (dh_f32 * up * slope).to(torch.bfloat16)
        d_up = torch.where(up == up_raw, d_up, torch.zeros_like(d_up))
        d_gate = torch.where(gate == gate_raw, d_gate, torch.zeros_like(d_gate))
        h = (up * silu).to(torch.bfloat16)
    elif activation == 1:
        k_lin = math.sqrt(2.0 / math.pi)
        t = k_lin * (gate_raw + 0.044715 * gate_raw * gate_raw * gate_raw)
        th = torch.tanh(t)
        half = 0.5 * (1.0 + th)
        dt_dg = k_lin * (1.0 + 3.0 * 0.044715 * gate_raw * gate_raw)
        slope = half + gate_raw * (1.0 - th * th) * 0.5 * dt_dg
        gelu = (gate_raw * half).to(torch.bfloat16).to(torch.float32)
        d_up = (dh_f32 * gelu).to(torch.bfloat16)
        d_gate = (slope * (dh_f32 * up_raw).to(torch.bfloat16).to(torch.float32)).to(torch.bfloat16)
        h = (up_raw * gelu).to(torch.bfloat16)
    else:
        raise ValueError(f"Unsupported GLU activation: {activation}")

    dz = torch.cat([d_gate, d_up], dim=-1) if gate_first else torch.cat([d_up, d_gate], dim=-1)
    return dz, h


def ref_glu_bwd(
    dh: Tensor,
    z: Tensor,
    activation: int,
    gate_first: bool,
    clamp_limit: float,
    *,
    out_specs: dict[str, dict] | None = None,
) -> dict[str, Tensor]:
    """Reference for `glu_bwd`."""
    dz, h = _glu_backward_f32(dh, z, activation, gate_first, clamp_limit)
    out: dict[str, Tensor] = {"dz": dz}
    if out_specs:
        if "out_dz_fp8" in out_specs or "out_dz_scale" in out_specs:
            dz_q, dz_s = _pack_mxfp8_row(dz)
            out["out_dz_fp8"] = dz_q
            out["out_dz_scale"] = dz_s
        if "out_h" in out_specs:
            out["out_h"] = h
    return out


def ref_glu_quantize_mxfp8_bwd(
    dh: Tensor,
    z: Tensor,
    activation: int,
    gate_first: bool,
    clamp_limit: float,
) -> dict[str, Tensor]:
    """Reference for `glu_quantize_mxfp8_bwd`."""
    dz, h = _glu_backward_f32(dh, z, activation, gate_first, clamp_limit)
    dz_row, dz_row_scale = _pack_mxfp8_row(dz)
    dz_col, dz_col_scale = _pack_mxfp8_col(dz)
    h_col, h_col_scale = _pack_mxfp8_col(h)
    return {
        "dz_row": dz_row,
        "dz_row_scale": dz_row_scale,
        "dz_col": dz_col,
        "dz_col_scale": dz_col_scale,
        "h_col": h_col,
        "h_col_scale": h_col_scale,
    }
