import torch
import torch.nn.functional as F

from .reference.quantize import _quantize_mxfp8_row


def _reject(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except (RuntimeError, ValueError, TypeError):
        return
    raise AssertionError(f"{fn.__name__} accepted invalid inputs")


def _bytes(actual, expected):
    for value, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(
            value.view(torch.uint8), ref.view(torch.uint8), atol=0, rtol=0
        )


def check_norm(z):
    x = torch.ones(4, 128, dtype=torch.bfloat16, device="cuda")
    gains = torch.tensor(
        [[0] * 4, [2**-120] * 4, [446, 448, 450, 0], [223, 224, 225, 2**-120]],
        device=x.device,
        dtype=x.dtype,
    ).repeat_interleave(32, dim=1)
    cu = torch.tensor([0, 1, 2, 3, 4], device=x.device, dtype=torch.int32)
    for packed in (False, True):
        args = (x, gains, cu) if packed else (x, gains)
        norm = z.rms_norm_varlen if packed else z.rms_norm
        mx = z.rms_norm_varlen_quantize_mxfp8 if packed else z.rms_norm_quantize_mxfp8
        fp = z.rms_norm_varlen_quantize_fp8 if packed else z.rms_norm_quantize_fp8
        y = norm(*args)
        torch.testing.assert_close(y, gains, atol=0, rtol=0)
        codes, scales = mx(*args)
        _bytes((codes, scales), _quantize_mxfp8_row(y))
        assert scales.view(torch.uint8)[0, 0, 1, 0].item() == 1
        _, linear = fp(*args, scale_dtype=torch.uint8)
        assert linear.view(torch.uint8)[1, 0].item() == 0
        s1d = torch.empty(4, dtype=torch.uint8, device=x.device)
        fp(*args, scale_dtype=torch.uint8, scale_out=s1d)
        torch.testing.assert_close(s1d, linear.squeeze(-1), atol=0, rtol=0)
        sb1 = torch.empty(4, 1, dtype=torch.uint8, device=x.device)
        fp(*args, granularity="block128", scale_dtype=torch.uint8, scale_out=sb1)
        _reject(fp, *args, scale_out=linear)
        _reject(
            fp,
            *args,
            scale_dtype=torch.uint8,
            scale_out=torch.empty(4, 1, device=x.device),
        )
        alias_scale = torch.empty(1, 1, dtype=torch.uint8, device=x.device).expand(4, 1)
        _reject(fp, *args, scale_dtype=torch.uint8, scale_out=alias_scale)
    _reject(z.rms_norm_varlen_quantize_fp8, x, gains, cu, granularity="tensorwise")
    _reject(z.rms_norm_residual_quantize_fp8, x, x, scale_dtype=torch.uint8)
    seq = x[:, None].expand(4, 4, 128).contiguous()
    for weight in (gains, gains.float(), gains[:, None], gains.float()[:, None]):
        torch.testing.assert_close(
            z.rms_norm(seq, weight), gains[:, None].expand_as(seq), atol=0, rtol=0
        )

    x128 = torch.randn(32, 128, dtype=torch.bfloat16, device=x.device)
    w128 = torch.randn(256, 128, dtype=torch.bfloat16, device=x.device)
    aq_e8, as_e8 = z.rms_norm_quantize_fp8(x128, granularity="rowwise", scale_dtype=torch.uint8)
    bq_rw, bs_rw = z.quantize_fp8(w128, granularity="rowwise", scale_layout="linear", scale_dtype=torch.float32)
    _reject(z.gemm_fp8, aq_e8, bq_rw, as_e8, bs_rw)
    aq_f32, as_f32 = z.rms_norm_quantize_fp8(x128, granularity="rowwise", scale_dtype=torch.float32)
    y_rw = z.gemm_fp8(aq_f32, bq_rw, as_f32, bs_rw)
    y_rw_ref = F.linear(aq_f32.float() * as_f32, bq_rw.float() * bs_rw).to(torch.bfloat16)
    torch.testing.assert_close(y_rw.float(), y_rw_ref.float(), atol=5e-2, rtol=2e-2)
    bad_up_scale = torch.full((256, 1), 127, dtype=torch.uint8, device=x.device)
    _reject(z.gemm_fp8_gated, aq_f32, bq_rw, bq_rw, as_f32, bs_rw, bad_up_scale)
    aq_b, as_b = z.rms_norm_quantize_fp8(x128, granularity="block128", scale_dtype=torch.uint8)
    bq_t, bs_t = z.quantize_fp8(w128, granularity="tile128", scale_layout="linear", scale_dtype=torch.uint8)
    y_blk = z.gemm_fp8(aq_b, bq_t, as_b, bs_t)
    assert y_blk.shape == (32, 256) and torch.isfinite(y_blk.float()).all()


def _replay(z, routing, mx):
    recipes = [
        routing(
            dict(
                tokens=31,
                experts=32,
                top_k=8,
                alignment=128,
                pattern=pattern,
                weights="powers",
            ),
            "cuda",
        )
        for pattern in ("concentrated", "balanced")
    ]
    maps = {key: t.clone() for key, t in recipes[0].items()}
    x = torch.ones(31, 128, device="cuda", dtype=torch.bfloat16)
    tags = torch.tensor(
        [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
            18, 20, 22, 24, 26, 28, 30, 32, 36, 40, 44, 48, 52, 56, 60, 64,
        ],
        device=x.device,
        dtype=torch.int64,
    )
    w = (tags[:, None, None] * torch.eye(128, device=x.device)).bfloat16()
    a = x.new_full((4344, 128), -1)
    y = torch.full_like(a, -2)
    order, offsets = maps["padded_order"], maps["padded_offsets"]
    if mx:
        q, s = z.quantize_mxfp8(x)
        aq = q.new_empty(a.shape)
        scale = s.new_empty((34, 1, 32, 16))
        eye = torch.eye(128, device=x.device, dtype=x.dtype)
        q_eye, s_eye = z.quantize_mxfp8(eye)
        w_mx_g = q_eye.repeat(32, 1, 1)
        s_mx_g = s_eye.repeat(32, 1, 1, 1, 1)
        w_mx_d, s_mx_d = z.quantize_mxfp8(w)
        h_mx = q.new_empty(a.shape)
        hs_mx = s.new_empty((34, 1, 32, 16))
        y_mx = torch.full_like(a, -3)

    def run():
        z.dispatch_tokens_bf16(x, order, offsets, top_k=8, out=a)
        z.grouped_gemm_bf16(a, w, offsets, out=y)
        out_bf = z.combine_tokens_bf16(
            y,
            maps["gather_index"],
            maps["padded_to_src"],
            maps["combine_sorted"],
            top_k=8,
        )
        if not mx:
            return out_bf, None
        torch.ops.zfa.zfa_dispatch_tokens_mxfp8.default(
            q, s, order, offsets, 8, aq, scale
        )
        torch.ops.zfa.zfa_grouped_gemm_mxfp8_glu_quantize.default(
            aq, w_mx_g, w_mx_g, scale, s_mx_g, s_mx_g, offsets, 0, float("inf"), 128, h_mx, hs_mx
        )
        z.grouped_gemm_mxfp8(h_mx, w_mx_d, hs_mx, s_mx_d, offsets, out=y_mx)
        out_mx = z.combine_tokens_bf16(
            y_mx,
            maps["gather_index"],
            maps["padded_to_src"],
            maps["combine_sorted"],
            top_k=8,
        )
        return out_bf, out_mx

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out_bf, out_mx = run()
    torch.cuda.current_stream().wait_stream(stream)
    for index, used in ((0, 1024), (1, 4096), (0, 1024)):
        for name, t in maps.items():
            t.copy_(recipes[index][name])
        a.fill_(-1)
        y.fill_(-2)
        if mx:
            aq.view(torch.uint8).fill_(173)
            scale.view(torch.uint8).fill_(173)
            h_mx.view(torch.uint8).fill_(173)
            hs_mx.view(torch.uint8).fill_(173)
            y_mx.fill_(-3)
        graph.replay()
        ids = torch.arange(248, device=x.device) % (32 if index else 8)
        weights = 2 ** (torch.arange(248, device=x.device) % 4)
        expected = (tags[ids] * weights).view(31, 8).sum(1).bfloat16()
        torch.testing.assert_close(
            out_bf, expected[:, None].expand_as(out_bf), rtol=0, atol=0
        )
        assert (a[used:] == -1).all() and (y[used:] == -2).all()
        if mx:
            expected_mx = ((tags[ids].float() * 0.75) * weights).view(31, 8).sum(1).bfloat16()
            torch.testing.assert_close(
                out_mx, expected_mx[:, None].expand_as(out_mx), rtol=0, atol=0
            )
            assert (aq.view(torch.uint8)[used:] == 173).all()
            assert (scale.view(torch.uint8)[used // 128 :] == 173).all()
            assert (h_mx.view(torch.uint8)[used:] == 173).all()
            assert (hs_mx.view(torch.uint8)[used // 128 :] == 173).all()
            assert (y_mx[used:] == -3).all()


def _grouped_mxfp8_replay(z):
    rows, k, hidden = 391, 512, 137
    x = torch.ones(rows, k, device="cuda", dtype=torch.bfloat16)
    a, sa = z.quantize_mxfp8(x)

    def padded(q):
        storage = q.new_zeros((*q.shape[:-1], k + 16))
        return storage[..., :k].copy_(q)

    a = padded(a)
    eye = torch.eye(k, device=x.device, dtype=x.dtype)[128:].flip(0)

    def weights(tags, planes):
        w = x.new_zeros((3, planes * 384, k))
        w[:, -384:] = tags[:, None, None] * eye
        q, s = z.quantize_mxfp8(w)
        return padded(q)[:, -384:], s[:, -3:]

    gate_vals = x.new_tensor([1.5, 2, 4])
    up_vals = x.new_tensor([4, 1.25, 0.75])
    gate, sg = weights(gate_vals, 2)
    up, su = weights(up_vals, 3)
    offsets = torch.zeros(4, device=x.device, dtype=torch.int32)
    y = x.new_empty((rows, 141))
    h = a.new_empty((rows, 256))
    hs = sa.new_empty((4, 2, 32, 16))

    def run():
        z.grouped_gemm_mxfp8(a, gate, sa, sg, offsets, out=y[:, :hidden])
        torch.ops.zfa.zfa_grouped_gemm_mxfp8_glu_quantize.default(
            a, gate, up, sa, sg, su, offsets, 0, 2.0, hidden, h, hs
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    for bounds in ([0, 128, 128, 384], [0, 0, 0, 0], [0, 0, 256, 256]):
        offsets.copy_(offsets.new_tensor(bounds))
        y.fill_(-3)
        h.view(torch.uint8).fill_(173)
        hs.view(torch.uint8).fill_(173)
        graph.replay()
        used = bounds[-1]
        assert (y[used:] == -3).all() and (y[:, hidden:] == -3).all()
        assert (h.view(torch.uint8)[used:] == 173).all()
        assert (hs.view(torch.uint8)[used // 128 :] == 173).all()
        for e, (start, end) in enumerate(zip(bounds, bounds[1:])):
            if start == end:
                continue
            assert (y[start:end, :hidden] == gate_vals[e]).all()
            value = F.silu(gate_vals[e].clamp_max(2)) * up_vals[e].clamp_max(2)
            _bytes(
                (h[start:end], hs[start // 128 : end // 128]),
                _quantize_mxfp8_row(value.expand(end - start, hidden)),
            )


def _dense_views(z, x):
    for mx in (True, False):
        quant = z.quantize_mxfp8 if mx else z.quantize_fp8
        glu = z.gemm_mxfp8_glu_quantize if mx else z.gemm_fp8_glu_quantize
        q, s = quant(x)
        eye = torch.eye(128, device=x.device, dtype=x.dtype)
        w, ws = quant(torch.cat((eye * 2, eye * 4, eye / 2, eye * 8)))
        expected = glu(q, w[:256], s, ws[: ws.shape[0] // 2])
        step = ws.shape[0] // 4
        for reverse in (False, True):
            g, u = (1, 0) if reverse else (0, 1)
            args = (
                q,
                w[128 * g : 128 * (g + 1)],
                w[128 * u : 128 * (u + 1)],
                s,
                ws[step * g : step * (g + 1)],
                ws[step * u : step * (u + 1)],
            )
            ref = glu(q, w[:256], s, ws[: 2 * step], gate_first=not reverse)
            _bytes(glu(*args), ref)
            _bytes(glu(*(t.clone() for t in args)), ref)
        tail_args = (q, w[:128], w[128:256], s, ws[:step], ws[step : 2 * step])
        tail_ref = glu(q, w[:256], s, ws[: 2 * step], hidden=96)
        _bytes(glu(*tail_args, hidden=96), tail_ref)
        w[384:].copy_(w[128:256])
        ws[3 * step :].copy_(ws[step : 2 * step])
        args = (q, w[:128], w[384:], s, ws[:step], ws[3 * step :])
        _bytes(glu(*args), expected)

        def trace(*inputs):
            return glu(*inputs)

        compiled = torch.compile(
            trace, fullgraph=True, dynamic=True, options={"cpp_wrapper": True}
        )
        _bytes(compiled(*args), expected)
        if not mx:
            _, e = z.rms_norm_quantize_fp8(x, scale_dtype=torch.uint8)
            _reject(z.gemm_fp8, q, w[:128], e, ws[:128])
            _reject(z.gemm_fp8_glu_quantize, q, w[:256], e, ws[:256])
            _reject(z.gemm_fp8_glu_quantize, q, w[:128], w[128:256], e, ws[:128], ws[128:256])


def check_moe(z, routing, mx):
    _router(z, mx)
    _replay(z, routing, mx)
    x = torch.ones(2, 128, dtype=torch.bfloat16, device="cuda")
    eye = torch.eye(128, device=x.device, dtype=x.dtype)
    params = dict(
        tokens=2, experts=3, top_k=2, alignment=128, pattern="tagged", weights="powers"
    )
    maps = routing(params, x.device)
    maps["combine_sorted"].fill_(0.3)
    w = eye.repeat(3, 1, 1)
    _reject(z.grouped_gemm_bf16, x.clone().requires_grad_(), w, maps["padded_offsets"])
    _reject(
        z.dispatch_tokens_bf16,
        x[:0],
        maps["padded_order"][:0],
        maps["padded_offsets"][:1],
        top_k=2,
    )
    _reject(
        z.combine_tokens_bf16,
        x,
        maps["gather_index"][:3],
        maps["padded_to_src"],
        maps["combine_sorted"],
        top_k=2,
    )
    args = (x, w, w, w)
    y = z.routed_mlp_bf16(*args, **maps, top_k=2)
    h = torch.nn.functional.silu(x.float()).bfloat16()
    torch.testing.assert_close(y, (h.float() * 0.6).bfloat16(), atol=0, rtol=0)
    ys = z.routed_mlp_bf16(*args, **maps, top_k=2, shared=(eye, eye, eye))
    torch.testing.assert_close(ys, y + h, atol=0, rtol=0)
    x_empty = x[:0]
    w_down_wide = torch.zeros(3, 256, 128, dtype=x.dtype, device=x.device)
    empty_bf = z.routed_mlp_bf16(x_empty, w, w, w_down_wide, **maps, top_k=2)
    assert (
        empty_bf.shape == (0, 256)
        and empty_bf is not x_empty
        and empty_bf.untyped_storage().data_ptr()
        != x_empty.untyped_storage().data_ptr()
    )
    if not mx:
        return
    _grouped_mxfp8_replay(z)
    _dense_views(z, x)
    q, s = z.quantize_mxfp8(eye)
    b = q.repeat(3, 1, 1)
    bs = s.repeat(3, 1, 1, 1, 1)
    weights = (b, b, b, bs, bs, bs)
    y = z.routed_mlp_mxfp8(x, *weights, **maps, top_k=2)
    torch.testing.assert_close(y, torch.full_like(x, 0.75 * 0.6), atol=0, rtol=0)
    xq, xs = z.quantize_mxfp8(x)
    y_preq = z.routed_mlp_mxfp8(xq, *weights, **maps, top_k=2, x_scale=xs)
    torch.testing.assert_close(y_preq, y, atol=0, rtol=0)
    ys = z.routed_mlp_mxfp8(
        x, *weights, **maps, top_k=2, shared=(q, q, q), shared_scales=(s, s, s)
    )
    torch.testing.assert_close(ys, y + 0.75, atol=0, rtol=0)
    _reject(z.routed_mlp_mxfp8, x_empty, *weights, **maps, top_k=2, shared=(q, q, q))
    empty_mx = z.routed_mlp_mxfp8(x_empty, *weights, **maps, top_k=2)
    assert (
        empty_mx.shape == x_empty.shape
        and empty_mx is not x_empty
        and empty_mx.untyped_storage().data_ptr()
        != x_empty.untyped_storage().data_ptr()
    )


def _router(z, mx):
    import os
    import tempfile

    from .reference.moe import ref_sort_routing

    x = torch.ones(31, 128, device="cuda", dtype=torch.bfloat16)
    eye = torch.eye(128, device=x.device, dtype=x.dtype).repeat(4, 1, 1)
    down = (
        eye * torch.tensor([1, 1, 2, 2], device=x.device, dtype=x.dtype)[:, None, None]
    )
    x0 = torch.zeros(31, 4, device=x.device)
    x1 = x0.clone()
    x1[1::2, 2:] = 1
    args = (x, eye, down)
    if mx:
        args += (*z.quantize_mxfp8(eye), *z.quantize_mxfp8(down))

    class Routed(torch.nn.Module):
        def forward(self, logits, x, eye, down, *quantized):
            maps = z.route_tokens(logits, top_k=2)
            bf = z.routed_mlp_bf16(x, eye, eye, down, *maps[:5], top_k=2)
            out = (maps[1], bf)
            if mx:
                q, s, d, ds = quantized
                out += (z.routed_mlp_mxfp8(x, q, q, d, s, s, ds, *maps[:5], top_k=2),)
            return out

    def expected(logits):
        factor = 1 + logits[:, 2:3]
        offsets = [0, 128, 256, 384, 512] if logits is x1 else [0, 128, 256, 256, 256]
        result = (
            torch.tensor(offsets, device=x.device, dtype=torch.int32),
            (F.silu(x.float()) * factor).bfloat16(),
        )
        if mx:
            result += ((0.75 * factor).expand_as(x).bfloat16(),)
        return result

    mod = Routed().eval()
    compiled = torch.compile(mod, fullgraph=True, options={"cpp_wrapper": True})
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "route.pt2")
        exported = torch.export.export(mod, (x0, *args))
        torch._inductor.aoti_compile_and_package(exported, package_path=path)
        loaded = torch._inductor.aoti_load_package(path)
        for logits in (x0, x1):
            for fn in (mod, compiled, loaded):
                _bytes(fn(logits, *args), expected(logits))

    buf = x0.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _bytes(mod(buf, *args), expected(x0))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = mod(buf, *args)
        for logits in (x0, x1, x0):
            buf.copy_(logits)
            graph.replay()
            _bytes(result, expected(logits))
    torch.cuda.current_stream().wait_stream(stream)

    rows = torch.arange(31, device=x.device, dtype=torch.int32) % 2
    bias = x1[:2].clone()
    pairs = z.select_experts(x0, top_k=2, bias=bias, bias_rows=rows)
    _bytes(
        z.route_tokens_with_row_counts(x0, bias, rows, top_k=2),
        ref_sort_routing(*pairs, rows, 4, 128, -1, 2).values(),
    )
    _reject(z.select_experts, x0.clone().requires_grad_(), top_k=2)
    _reject(z.select_experts, x0.t(), top_k=2)
    _reject(z.select_experts, x0, top_k=2, n_group=2, score_mode="softmax")
    _reject(z.select_experts, x0, top_k=2, route_scale=float("nan"))
    _reject(z.select_experts, x0, top_k=2, route_scale=1e300)
    _reject(z.select_experts, x0, top_k=2, route_scale=1e-50)
    _reject(z.select_experts, x0, top_k=2, eps=-1)
    _reject(z.sort_routing, *pairs, num_experts=4, pad_align=32)
    _reject(z.sort_routing, *pairs, num_experts=4, expert_start=-2)
    _reject(z.sort_routing, *pairs, num_experts=4, expert_start=1 << 40)

    # Signed-zero tie breaking (-0.0 == +0.0 -> lower expert ID) and sqrtsoftplus near-tie separation.
    neg_zero = torch.tensor([[-0.0, 0.0]], device=x.device, dtype=torch.float32)
    nz_bias = torch.tensor([-0.5, -0.5], device=x.device, dtype=torch.float32)
    nz_ids, _ = z.select_experts(neg_zero, top_k=1, bias=nz_bias, score_mode="sigmoid_renorm")
    assert nz_ids.item() == 0
    near = torch.tensor([[-3.296875, -3.2968738079071045]], device=x.device, dtype=torch.float32)
    near_ids, _ = z.select_experts(near, top_k=1, score_mode="sqrtsoftplus_renorm")
    assert near_ids.item() == 1

    # Extreme negative external IDs must not wrap into valid expert range under expert_start > 0.
    neg_ids = torch.full((4, 4), -(1 << 31), device=x.device, dtype=torch.int32)
    neg_w = torch.ones((4, 4), device=x.device, dtype=torch.float32)
    neg_out = z.sort_routing(neg_ids, neg_w, num_experts=8, pad_align=128, expert_start=1)
    assert (neg_out[5] == 0).all() and (neg_out[2] == -1).all()

    # Standalone sort_routing supports K > 32.
    wide_ids = torch.arange(16 * 40, device=x.device, dtype=torch.int32).view(16, 40) % 64
    wide_w = torch.randn(16, 40, device=x.device, dtype=torch.float32)
    _bytes(
        z.sort_routing(wide_ids, wide_w, num_experts=64, pad_align=128),
        ref_sort_routing(wide_ids, wide_w, None, 64, 128, -1, 0).values(),
    )

    # Explicit C ABI workspace checks: None accepted for M <= 512, None and undersized rejected for M > 512.
    def _raw_sort(ids_t, w_t, ws):
        m = ids_t.numel()
        cap = m + 128 * 32
        outs = (
            torch.empty(cap, device=x.device, dtype=torch.int32),
            torch.empty(33, device=x.device, dtype=torch.int32),
            torch.empty(m, device=x.device, dtype=torch.int32),
            torch.empty(cap, device=x.device, dtype=torch.int32),
            torch.empty(m, device=x.device, dtype=torch.float32),
            torch.empty(32, device=x.device, dtype=torch.int32),
            None,
            ws,
        )
        torch.ops.zfa.zfa_sort_routing.default(ids_t, w_t, None, 32, 128, -1, 0, *outs)
        return outs[:6]

    small_ids = torch.arange(512, device=x.device, dtype=torch.int32).view(64, 8) % 32
    small_w = torch.ones((64, 8), device=x.device, dtype=torch.float32)
    _bytes(
        _raw_sort(small_ids, small_w, None),
        ref_sort_routing(small_ids, small_w, None, 32, 128, -1, 0).values(),
    )
    large_ids = torch.arange(520, device=x.device, dtype=torch.int32).view(65, 8) % 32
    large_w = torch.ones((65, 8), device=x.device, dtype=torch.float32)
    _reject(_raw_sort, large_ids, large_w, None)
    _reject(_raw_sort, large_ids, large_w, torch.empty(16, device=x.device, dtype=torch.uint8))

    # Appending filtered pairs crosses the workspace threshold without
    # changing the local routes. Compare every defined prefix byte.
    ids = torch.arange(520, device=x.device, dtype=torch.int32).view(-1, 8) % 37
    ids[-1].fill_(0)
    w = torch.randn(ids.shape, device=x.device)
    for pad in (1, 128):
        small, large = (
            z.sort_routing(
                ids[:n], w[:n], num_experts=36, expert_start=1, pad_align=pad
            )
            for n in (64, 65)
        )
        _bytes(small, [b[: a.numel()] for a, b in zip(small, large, strict=True)])
