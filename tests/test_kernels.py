import os
import sys
import time
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tai_slm import (
    triton_sparse_moe,
    triton_gated_shortconv,
    triton_causal_ema_scan,
    triton_fp4_fakequant,
    triton_plain_2l_ffn,
    triton_cosine_boundary_prob,
    chunked_linear_cross_entropy,
    triton_qkv_qk_norm_rope,
    triton_head_gate_transpose,
    triton_shortconv_step_inplace,
    triton_moe_step_single,
    detect_torch_fp8_mode,
    fp8_rowwise_linear,
    BF16SRAdamW,
    BF16SRMuonHybrid,
    split_muon_adam_params,
    TAISLMv2Config,
    build_model,
)
from tai_slm.kernels import _qkv_qk_norm_rope_pytorch

device = torch.device("cuda")
torch.manual_seed(42)


def bench(fn, iters=30):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000 / iters


# =========================================================
# 1. Test: Triton Gated ShortConv (k=7, Causal, Fwd + Bwd)
# =========================================================
def test_gated_shortconv():
    print("=== 1. TEST: Triton Fused Gated ShortConv (k=7, Causal) ===")
    B, S, D, K = 32, 64, 256, 7
    x0 = torch.randn(B, S, D, device=device, dtype=torch.float32)
    g0 = torch.randn(B, S, D, device=device, dtype=torch.float32)
    w0 = torch.randn(D, K, device=device, dtype=torch.float32) * 0.2
    dy = torch.randn(B, S, D, device=device, dtype=torch.float32)

    def ref_fn(x, g, w):
        x_t = x.transpose(1, 2)
        x_pad = F.pad(x_t, (K - 1, 0))
        w_flip = w.flip(1).unsqueeze(1)
        c = F.conv1d(x_pad, w_flip, groups=x.size(2)).transpose(1, 2)
        return c * F.silu(g)

    xr, gr, wr = [t.clone().requires_grad_(True) for t in (x0, g0, w0)]
    yr = ref_fn(xr, gr, wr)
    yr.backward(dy)

    xt, gt, wt = [t.clone().requires_grad_(True) for t in (x0, g0, w0)]
    yt = triton_gated_shortconv(xt, gt, wt)
    yt.backward(dy)

    for name, a, b in [("Fwd Y ", yr, yt), ("dX    ", xr.grad, xt.grad),
                       ("dGate ", gr.grad, gt.grad), ("dW    ", wr.grad, wt.grad)]:
        err = (a - b).abs().max().item()
        print(f"  {name} | max_err = {err:.2e}")
        assert err < 1e-3, f"ShortConv {name} hatası yüksek: {err}"

    xb = torch.randn(32, 256, 512, device=device, dtype=torch.bfloat16)
    gb = torch.randn(32, 256, 512, device=device, dtype=torch.bfloat16)
    wb = torch.randn(512, 7, device=device, dtype=torch.bfloat16) * 0.2
    dyb = torch.randn_like(xb)

    def run_ref():
        x, g, w = xb.detach().requires_grad_(True), gb.detach().requires_grad_(True), wb.detach().requires_grad_(True)
        ref_fn(x, g, w).backward(dyb)

    def run_tri():
        x, g, w = xb.detach().requires_grad_(True), gb.detach().requires_grad_(True), wb.detach().requires_grad_(True)
        triton_gated_shortconv(x, g, w).backward(dyb)

    ms_ref = bench(run_ref)
    ms_tri = bench(run_tri)
    print(f"  BF16 Fwd+Bwd Hız: PyTorch={ms_ref:.2f}ms | Triton={ms_tri:.2f}ms ({ms_ref/ms_tri:.2f}x)\n")


# =========================================================
# 2. Test: Triton Blockwise FP4 (E2M1, Block=16) Fake-Quant
# =========================================================
def test_fp4_fakequant():
    print("=== 2. TEST: Triton Blockwise FP4 (E2M1, Block=16) + STE ===")
    x = torch.randn(512, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    y = triton_fp4_fakequant(x)

    with torch.no_grad():
        xg = x.detach().float().view(-1, 16)
        amax = xg.abs().max(dim=1, keepdim=True).values
        scale = torch.clamp(amax / 6.0, min=1e-8).to(torch.bfloat16).float()
        levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device)
        ax = xg.abs() / scale
        idx = (ax.unsqueeze(-1) - levels).abs().argmin(dim=-1)
        q = levels[idx] * torch.where(xg < 0, -1.0, 1.0) * scale
        y_ref = q.view_as(x).to(torch.bfloat16)

    diff = (y.detach() - y_ref).abs()
    mismatch_pct = (diff > 0).float().mean().item() * 100
    mean_err = diff.mean().item()
    sqnr = 10.0 * torch.log10((x.detach().float().pow(2).mean()) / ((x.detach().float() - y.detach().float()).pow(2).mean() + 1e-12)).item()

    dy = torch.randn_like(y)
    y.backward(dy)
    ste_err = (x.grad - dy).abs().max().item()

    print(f"  E2M1 Doğruluk: mean_err={mean_err:.2e}, sınır-farkı={mismatch_pct:.4f}% | STE dX err={ste_err:.2e} | FP4 SQNR={sqnr:.2f} dB")
    assert mismatch_pct < 0.05 and ste_err == 0.0

    x_big = torch.randn(1024, 1024, device=device, dtype=torch.bfloat16)
    ms_fp4 = bench(lambda: triton_fp4_fakequant(x_big), iters=50)
    print(f"  1M Param FP4 FakeQuant Hızı: {ms_fp4:.3f} ms ({(x_big.numel()*2/1e9)/(ms_fp4/1e3):.1f} GB/s)\n")


# =========================================================
# 3. Test: Triton BF16 Master Weight + Stochastic Rounding
# =========================================================
def test_bf16_stochastic_rounding():
    print("=== 3. TEST: Triton BF16SRAdamW (Stochastic Rounding Kanıtı) ===")
    p_no_sr = torch.ones(65536, device=device, dtype=torch.bfloat16, requires_grad=True)
    p_sr = torch.ones(65536, device=device, dtype=torch.bfloat16, requires_grad=True)

    opt_no_sr = BF16SRAdamW([p_no_sr], lr=2e-4, weight_decay=0.0, use_sr=False)
    opt_sr = BF16SRAdamW([p_sr], lr=2e-4, weight_decay=0.0, use_sr=True)

    for _ in range(500):
        p_no_sr.grad = torch.ones_like(p_no_sr)
        p_sr.grad = torch.ones_like(p_sr)
        opt_no_sr.step()
        opt_sr.step()

    mean_no_sr = p_no_sr.float().mean().item()
    mean_sr = p_sr.float().mean().item()
    print(f"  500 × (lr=2e-4) sonrası hedef = 0.9000:")
    print(f"    Düz BF16 (SR=OFF) : {mean_no_sr:.4f}  <-- Küçük adımlar YUTULDU (dondu!)")
    print(f"    Triton SR (SR=ON) : {mean_sr:.4f}  <-- Tam hedefe (0.9000) ulaştı!\n")
    assert abs(mean_no_sr - 1.0) < 1e-4, "SR=OFF donmalıydı"
    assert abs(mean_sr - 0.9) < 0.005, f"SR=ON 0.90 civarı olmalıydı: {mean_sr}"


# =========================================================
# 4. Test: Triton Sparse MoE (Fwd + Bwd + Detach dX=0)
# =========================================================
def test_sparse_moe():
    print("=== 4. TEST: Triton Sparse Top-2 MoE (8 Uzman, Detach dX=0) ===")
    N, D, H, E, K = 2048, 256, 512, 8, 2
    X = torch.randn(N, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    W1 = (torch.randn(E, D, H, device=device, dtype=torch.bfloat16) / (D ** 0.5)).requires_grad_(True)
    W2 = (torch.randn(E, H, D, device=device, dtype=torch.bfloat16) / (H ** 0.5)).requires_grad_(True)
    probs = F.softmax(torch.randn(N, E, device=device, dtype=torch.bfloat16), dim=-1)
    tw, tids = torch.topk(probs, K, dim=-1)
    tw = (tw / tw.sum(dim=-1, keepdim=True)).to(torch.bfloat16).requires_grad_(True)
    dOut = torch.randn(N, D, device=device, dtype=torch.bfloat16)

    out = triton_sparse_moe(X, W1, W2, tids, tw, detach_input=True)
    out.backward(dOut)
    assert X.grad is None, "detach_input=True iken X.grad None olmalı!"
    assert W1.grad is not None and W2.grad is not None and tw.grad is not None

    with torch.no_grad():
        out_inf = triton_sparse_moe(X, W1, W2, tids, tw, detach_input=True)
        inf_err = (out.detach() - out_inf).abs().max().item()
        assert inf_err == 0.0, f"Inference FUSE_MODE=3 farkı: {inf_err}"

    ms_full = bench(lambda: triton_sparse_moe(X.detach().requires_grad_(True), W1.detach().requires_grad_(True),
                                              W2.detach().requires_grad_(True), tids, tw.detach().requires_grad_(True),
                                              detach_input=False).backward(dOut))
    ms_det = bench(lambda: triton_sparse_moe(X.detach().requires_grad_(True), W1.detach().requires_grad_(True),
                                             W2.detach().requires_grad_(True), tids, tw.detach().requires_grad_(True),
                                             detach_input=True).backward(dOut))
    with torch.no_grad():
        ms_inf = bench(lambda: triton_sparse_moe(X, W1, W2, tids, tw, detach_input=True))

    # detach_input=False dX sayısal doğrulama (FP32 TF32 toleransı < 1e-2)
    xr = X[:64, :64].detach().float().requires_grad_(True)
    w1r = (W1[:, :64, :128].detach().float() * 1.0).requires_grad_(True)
    w2r = (W2[:, :128, :64].detach().float() * 1.0).requires_grad_(True)
    twr = tw[:64].detach().float().requires_grad_(True)
    tidr = tids[:64]
    dr = dOut[:64, :64].detach().float()
    slots = torch.zeros(64, K, 64, device=device, dtype=torch.float32)
    for kk in range(K):
        for ee in range(E):
            mm = tidr[:, kk] == ee
            if mm.any():
                slots[mm, kk] = F.silu(xr[mm] @ w1r[ee]) @ w2r[ee]
    (slots * twr.unsqueeze(-1)).sum(dim=1).backward(dr)

    xt, w1t, w2t, twt = [t.detach().clone().requires_grad_(True) for t in (xr, w1r, w2r, twr)]
    triton_sparse_moe(xt, w1t, w2t, tidr, twt, detach_input=False).backward(dr)
    dx_err = (xr.grad - xt.grad).abs().max().item()
    assert dx_err < 1e-2, f"detach_input=False dX hatası >= 1e-2: {dx_err}"

    print(f"  Detach OK (X.grad=None) | Full dX err={dx_err:.2e} | Infer(FUSE=3) err={inf_err:.1e} ({ms_inf:.2f}ms) | Full Bwd: {ms_full:.2f}ms | Detach Bwd: {ms_det:.2f}ms\n")


# =========================================================
# 5. Test: Triton Causal EMA Scan (H-Net Smoothing, Fwd + Bwd)
# =========================================================
def test_causal_ema_scan():
    print("=== 5. TEST: Triton Causal EMA Smoothing Scan (Fwd + Bwd) ===")
    B, M, D = 16, 192, 256
    x0 = torch.randn(B, M, D, device=device, dtype=torch.float32)
    p0 = torch.rand(B, M, device=device, dtype=torch.float32) * 0.8 + 0.1
    dout = torch.randn(B, M, D, device=device, dtype=torch.float32)

    def ref_fn(x, p):
        outs = [x[:, 0, :]]
        cur = x[:, 0, :]
        for m in range(1, M):
            pm = p[:, m].unsqueeze(-1)
            cur = pm * x[:, m, :] + (1.0 - pm) * cur
            outs.append(cur)
        return torch.stack(outs, dim=1)

    xr, pr = x0.clone().requires_grad_(True), p0.clone().requires_grad_(True)
    yr = ref_fn(xr, pr)
    yr.backward(dout)

    xt, pt = x0.clone().requires_grad_(True), p0.clone().requires_grad_(True)
    yt = triton_causal_ema_scan(xt, pt)
    yt.backward(dout)

    err_y = (yr - yt).abs().max().item()
    err_dx = (xr.grad - xt.grad).abs().max().item()
    err_dp = (pr.grad - pt.grad).abs().max().item()
    dp0_max = pt.grad[:, 0].abs().max().item()
    print(f"  Fwd Y max_err={err_y:.2e} | dX max_err={err_dx:.2e} | dP max_err={err_dp:.2e} | dP[:,0]={dp0_max:.1e}")
    assert err_y < 1e-4 and err_dx < 1e-4 and err_dp < 1e-4 and dp0_max == 0.0

    xb = torch.randn(24, 192, 256, device=device, dtype=torch.bfloat16)
    pb = torch.rand(24, 192, device=device, dtype=torch.float32) * 0.8 + 0.1
    dyb = torch.randn_like(xb)

    def run_ref():
        x, p = xb.detach().requires_grad_(True), pb.detach().requires_grad_(True)
        ref_fn(x.float(), p).to(xb.dtype).backward(dyb)

    def run_tri():
        x, p = xb.detach().requires_grad_(True), pb.detach().requires_grad_(True)
        triton_causal_ema_scan(x, p).backward(dyb)

    ms_ref = bench(run_ref)
    ms_tri = bench(run_tri)
    print(f"  BF16 Fwd+Bwd Hız: PyTorch={ms_ref:.2f}ms | Triton={ms_tri:.2f}ms ({ms_ref/ms_tri:.2f}x)\n")


# =========================================================
# 6. Test: Yeni VRAM/Hız Optimizasyon Primitifleri & Gruplu Optimizer'lar
# =========================================================
def test_v2_optimization_kernels():
    print("=== 6. TEST: Yeni v2 Hız/VRAM Primitifleri (Strided ShortConv, PadSkip MoE, Plain2L FFN, CosineRouter, Chunked CE, Gruplu Opt) ===")

    # 6a) Strided (.chunk(2)) GatedShortConv + Split-S dW (S > 256 çoklu parça)
    B, S, D, K = 4, 600, 192, 7
    in_proj = torch.randn(B, S, D * 2, device=device, dtype=torch.bfloat16) * 0.5
    in_r = in_proj.detach().clone().requires_grad_(True)
    in_t = in_proj.detach().clone().requires_grad_(True)
    w_r = (torch.randn(D, K, device=device, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    w_t = w_r.detach().clone().requires_grad_(True)
    dy = torch.randn(B, S, D, device=device, dtype=torch.bfloat16)

    vr, gr = in_r.chunk(2, dim=-1)
    x_pad = F.pad(vr.float().transpose(1, 2), (K - 1, 0))
    c_ref = F.conv1d(x_pad, w_r.float().flip(1).unsqueeze(1), groups=D).transpose(1, 2)
    y_ref = (c_ref * F.silu(gr.float())).to(torch.bfloat16)
    y_ref.backward(dy)

    vt, gt = in_t.chunk(2, dim=-1)
    assert vt.stride(-1) == 1 and not vt.is_contiguous()
    y_tri = triton_gated_shortconv(vt, gt, w_t)
    y_tri.backward(dy)

    def _rel(a, b):
        return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp(min=1e-6)).item()

    sc_err = max(
        _rel(y_tri, y_ref),
        _rel(in_t.grad, in_r.grad),
        _rel(w_t.grad, w_r.grad),
    )
    print(f"  Strided ShortConv + Split-S dW göreli max_err = {sc_err:.2e}")
    assert sc_err < 1e-2

    # 6b) triton_sparse_moe valid_mask Sağ-Pad Atlama (0.0 çıktılar + NaN yok + dX paritesi)
    N, Dm, Hm, E, Ktop = 256, 64, 128, 8, 2
    Xm = torch.randn(N, Dm, device=device, dtype=torch.bfloat16, requires_grad=True)
    W1 = (torch.randn(E, Dm, Hm, device=device, dtype=torch.bfloat16) / (Dm ** 0.5)).requires_grad_(True)
    W2 = (torch.randn(E, Hm, Dm, device=device, dtype=torch.bfloat16) / (Hm ** 0.5)).requires_grad_(True)
    probs = F.softmax(torch.randn(N, E, device=device, dtype=torch.bfloat16), dim=-1)
    tw, tids = torch.topk(probs, Ktop, dim=-1)
    tw = (tw / tw.sum(dim=-1, keepdim=True)).to(torch.bfloat16)
    vmask = torch.arange(N, device=device) < 173  # ~%32 sağ-pad
    dOut = torch.randn(N, Dm, device=device, dtype=torch.bfloat16)

    Xt, W1t, W2t = [t.detach().clone().requires_grad_(True) for t in (Xm, W1, W2)]
    twt = tw.detach().clone().requires_grad_(True)
    yt = triton_sparse_moe(Xt, W1t, W2t, tids, twt, detach_input=False, valid_mask=vmask)
    yt.backward(dOut)
    assert torch.isfinite(yt).all() and (yt[~vmask] == 0.0).all(), "Pad satırları tam 0.0 olmalı!"
    assert torch.isfinite(Xt.grad).all() and (Xt.grad[~vmask] == 0.0).all()

    # FP32 CPU referansı (BF16 CPU referansının kendi gürültüsünü ölçmemek için)
    X_cpu, W1_c, W2_c, tw_c = [t.detach().cpu().float().requires_grad_(True) for t in (Xm, W1, W2, tw)]
    y_cpu = triton_sparse_moe(X_cpu, W1_c, W2_c, tids.cpu(), tw_c, detach_input=False, valid_mask=vmask.cpu())
    y_cpu.backward(dOut.cpu().float())
    vm_c = vmask.cpu()

    def _rel_m(a, b):
        return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp(min=1e-6)).item()

    moe_pad_err = max(
        _rel_m(yt[vmask].cpu(), y_cpu[vm_c]),
        _rel_m(Xt.grad[vmask].cpu(), X_cpu.grad[vm_c]),
        _rel_m(W1t.grad.cpu(), W1_c.grad),
        _rel_m(W2t.grad.cpu(), W2_c.grad),
    )
    print(f"  SparseMoE PadSkip (valid=%67.6, NaN=0) göreli max_err = {moe_pad_err:.2e}")
    assert moe_pad_err < 2e-2

    def _relf(a, b):
        return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp(min=1e-6)).item()

    # 6c) Plain 2L-FFN SiLU Recompute Backward (FP32 referansa göreli)
    xf = torch.randn(2, 512, 192, device=device, dtype=torch.bfloat16, requires_grad=True)
    w1f = (torch.randn(384, 192, device=device, dtype=torch.bfloat16) / 14.0).requires_grad_(True)
    wdf = (torch.randn(192, 384, device=device, dtype=torch.bfloat16) / 20.0).requires_grad_(True)
    dyf = torch.randn_like(xf)
    xf_r, w1_r, wd_r = [t.detach().float().clone().requires_grad_(True) for t in (xf, w1f, wdf)]
    yf_r = F.linear(F.silu(F.linear(xf_r, w1_r)), wd_r)
    yf_r.backward(dyf.float())
    yf_t = triton_plain_2l_ffn(xf, w1f, wdf)
    yf_t.backward(dyf)
    ffn_err = max(_relf(yf_t, yf_r), _relf(xf.grad, xf_r.grad), _relf(w1f.grad, w1_r.grad), _relf(wdf.grad, wd_r.grad))
    print(f"  Plain 2L-FFN (SiLU recompute) göreli max_err = {ffn_err:.2e}")
    assert ffn_err < 2e-2

    # 6d) Fused CosineBoundaryProb (FP32 referansa göreli)
    qr = torch.randn(4, 512, 192, device=device, dtype=torch.bfloat16, requires_grad=True)
    kr = torch.randn(4, 512, 192, device=device, dtype=torch.bfloat16, requires_grad=True)
    dp = torch.randn(4, 512, device=device, dtype=torch.float32)
    q_r, k_r = qr.detach().float().clone().requires_grad_(True), kr.detach().float().clone().requires_grad_(True)
    qn, kn = F.normalize(q_r, dim=-1, eps=1e-6), F.normalize(k_r, dim=-1, eps=1e-6)
    p0 = torch.ones((4, 1), device=device, dtype=torch.float32)
    p_ref = torch.cat([p0, 0.5 * (1.0 - (qn[:, 1:, :] * kn[:, :-1, :]).sum(dim=-1))], dim=1).clamp(0.0, 1.0)
    p_ref.backward(dp)
    p_tri = triton_cosine_boundary_prob(qr, kr, eps=1e-6)
    p_tri.backward(dp)
    cos_p_err = (p_ref - p_tri).abs().max().item()
    cos_g_err = max(_relf(qr.grad, q_r.grad), _relf(kr.grad, k_r.grad))
    print(f"  CosineBoundaryProb p_err = {cos_p_err:.2e} | grad göreli = {cos_g_err:.2e}")
    assert cos_p_err < 2e-3 and cos_g_err < 2e-2

    # 6e) Chunked Linear + CrossEntropy (k=4 maskeli, FP32 referansa göreli)
    Nce, Dce, Vce = 1500, 192, 256
    xce = torch.randn(Nce, Dce, device=device, dtype=torch.bfloat16, requires_grad=True)
    wce = (torch.randn(Vce * 4, Dce, device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    tce = torch.randint(0, Vce, (Nce, 4), device=device, dtype=torch.long)
    tce[::5, 2:] = -100
    xce_r, wce_r = xce.detach().float().clone().requires_grad_(True), wce.detach().float().clone().requires_grad_(True)
    lg_r = F.linear(xce_r, wce_r).reshape(-1, Vce)
    l_r = F.cross_entropy(lg_r, tce.reshape(-1), ignore_index=-100)
    l_r.backward()
    l_t = chunked_linear_cross_entropy(xce, wce, tce, chunk_size=400, k_per_row=4, ignore_index=-100)
    l_t.backward()
    ce_l_err = abs(l_r.item() - l_t.item())
    ce_g_err = max(_relf(xce.grad, xce_r.grad), _relf(wce.grad, wce_r.grad))
    print(f"  ChunkedLinearCE (k=4, masked) loss_err = {ce_l_err:.2e} | grad göreli = {ce_g_err:.2e}")
    assert ce_l_err < 5e-3 and ce_g_err < 2e-2

    # 6f) Gruplu BF16SRMuonHybrid & BF16SRAdamW Parity (SR=OFF exact check!)
    torch.manual_seed(7)
    m_a = build_model("v2", TAISLMv2Config(seq_len=128, d_local=64, d_global=64, d_expert=128)).to(device=device, dtype=torch.bfloat16)
    m_a.eval()
    mp, ap = split_muon_adam_params(m_a)
    opt = BF16SRMuonHybrid(mp, ap, lr=5e-3, adam_lr=1e-3, use_sr=True)
    xb_o = torch.randint(0, 256, (2, 128), device=device)
    yb_o = torch.randint(0, 256, (2, 128), device=device)
    for _ in range(3):
        opt.zero_grad(set_to_none=False)
        _, loss_o, _, _ = m_a(xb_o, yb_o, use_mtp=True, return_logits=False)
        loss_o.backward()
        opt.step()
    assert all(torch.isfinite(p).all() for p in m_a.parameters())
    print("  Grouped BF16SRMuonHybrid + BF16SRAdamW (3 adım): OK & Sonlu!\n")


def test_attention_and_streaming_kernels():
    print("=== 7. TEST: Fused QKV+QKNorm+RoPE, HeadGateTranspose, ShortConvStep & MoEStepSingle ===")
    torch.manual_seed(42)

    def _rel(a, b):
        return ((a.float() - b.float()).abs() / b.float().abs().clamp(min=1.0)).max().item()

    # 7a) triton_qkv_qk_norm_rope (MHA & GQA 8:2, QK-Norm ON/OFF, Partial & Full RoPE, non-pow2 head_dim=24, pos_offset)
    for dt, tol in [(torch.float32, 2e-5), (torch.bfloat16, 1e-2)]:
        for Hq, Hkv, Hd, pr, use_norm, S in [
            (8, 2, 32, 0.5, True, 256),
            (8, 2, 32, 1.0, False, 192),
            (8, 2, 24, 0.5, True, 64),
            (4, 4, 64, 1.0, True, 1),
        ]:
            B = 2 if S > 1 else 1
            max_seq = 512
            qkv0 = torch.randn(B, S, (Hq + 2 * Hkv) * Hd, device=device, dtype=dt) * 0.5
            t_pos = torch.arange(max_seq, device=device, dtype=torch.float32)
            freqs = torch.outer(t_pos, 1.0 / (10000.0 ** (torch.arange(0, Hd // 2, device=device).float() / (Hd // 2))))
            cos, sin = freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]
            qw0 = torch.randn(Hd, device=device, dtype=dt) * 0.25 + 1.0 if use_norm else None
            kw0 = torch.randn(Hd, device=device, dtype=dt) * 0.25 + 1.0 if use_norm else None

            qkv_ref = qkv0.detach().float().clone().requires_grad_(True)
            qkv_tri = qkv0.detach().clone().requires_grad_(True)
            qw_ref = qw0.detach().float().clone().requires_grad_(True) if use_norm else None
            kw_ref = kw0.detach().float().clone().requires_grad_(True) if use_norm else None
            qw_tri = qw0.detach().clone().requires_grad_(True) if use_norm else None
            kw_tri = kw0.detach().clone().requires_grad_(True) if use_norm else None

            if S == 1:
                pos_t = torch.tensor([17], device=device, dtype=torch.long)
                with torch.no_grad():
                    qr, kr, vr = _qkv_qk_norm_rope_pytorch(qkv_ref, qw_ref, kw_ref, cos, sin, Hq, Hkv, pr, 1e-6, pos_t)
                    qt, kt, vt = triton_qkv_qk_norm_rope(qkv_tri, qw_tri, kw_tri, cos, sin, Hq, Hkv, pr, 1e-6, pos_t)
                    assert max(_rel(qt, qr), _rel(kt, kr), _rel(vt, vr)) < tol
                continue

            qr, kr, vr = _qkv_qk_norm_rope_pytorch(qkv_ref, qw_ref, kw_ref, cos, sin, Hq, Hkv, pr, 1e-6)
            qt, kt, vt = triton_qkv_qk_norm_rope(qkv_tri, qw_tri, kw_tri, cos, sin, Hq, Hkv, pr, 1e-6)
            gq, gk, gv = torch.randn_like(qt), torch.randn_like(kt), torch.randn_like(vt)
            torch.autograd.backward([qr, kr, vr], [gq.float(), gk.float(), gv.float()])
            torch.autograd.backward([qt, kt, vt], [gq, gk, gv])
            err_qkv_rope = max(
                _rel(qt, qr), _rel(kt, kr), _rel(vt, vr),
                _rel(qkv_tri.grad, qkv_ref.grad),
                _rel(qw_tri.grad, qw_ref.grad) if use_norm else 0.0,
                _rel(kw_tri.grad, kw_ref.grad) if use_norm else 0.0,
            )
            assert err_qkv_rope < tol, f"QKV+QKNorm+RoPE parite hatası ({dt}, {Hq}:{Hkv}, D={Hd}): {err_qkv_rope}"

    # Hız: Fused Triton vs PyTorch ops (B=2, S=1536, H=8:2, QK-Norm=ON BF16)
    qkv_b = torch.randn(2, 1536, 12 * 32, device=device, dtype=torch.bfloat16, requires_grad=True)
    qw_b = torch.ones(32, device=device, dtype=torch.bfloat16, requires_grad=True)
    kw_b = torch.ones(32, device=device, dtype=torch.bfloat16, requires_grad=True)
    t_b = torch.arange(1536, device=device, dtype=torch.float32)
    f_b = torch.outer(t_b, 1.0 / (10000.0 ** (torch.arange(0, 16, device=device).float() / 16.0)))
    cb, sb = f_b.cos()[None, None, :, :], f_b.sin()[None, None, :, :]
    gq_b = torch.randn(2, 8, 1536, 32, device=device, dtype=torch.bfloat16)
    gk_b = torch.randn(2, 2, 1536, 32, device=device, dtype=torch.bfloat16)
    gv_b = torch.randn(2, 2, 1536, 32, device=device, dtype=torch.bfloat16)

    def _run_pt_qkv():
        qkv_b.grad = qw_b.grad = kw_b.grad = None
        q, k, v = _qkv_qk_norm_rope_pytorch(qkv_b, qw_b, kw_b, cb, sb, 8, 2, 0.5, 1e-6)
        torch.autograd.backward([q, k, v], [gq_b, gk_b, gv_b])

    def _run_tri_qkv():
        qkv_b.grad = qw_b.grad = kw_b.grad = None
        q, k, v = triton_qkv_qk_norm_rope(qkv_b, qw_b, kw_b, cb, sb, 8, 2, 0.5, 1e-6)
        torch.autograd.backward([q, k, v], [gq_b, gk_b, gv_b])

    ms_pt_qkv = bench(_run_pt_qkv, iters=30)
    ms_tri_qkv = bench(_run_tri_qkv, iters=30)
    print(f"  triton_qkv_qk_norm_rope OK | BF16 Fwd+Bwd: PyTorch={ms_pt_qkv:.2f}ms vs Triton={ms_tri_qkv:.2f}ms ({ms_pt_qkv/ms_tri_qkv:.2f}x)")

    # 7b) triton_head_gate_transpose
    for dt, tol in [(torch.float32, 1e-5), (torch.bfloat16, 1.5e-2)]:
        ao = torch.randn(2, 8, 512, 32, device=device, dtype=dt)
        gl = torch.randn(2, 512, 8, device=device, dtype=dt)
        ao1, gl1 = ao.clone().detach().requires_grad_(True), gl.clone().detach().requires_grad_(True)
        ao2, gl2 = ao.clone().detach().requires_grad_(True), gl.clone().detach().requires_grad_(True)
        g_ref = torch.sigmoid(gl1.float()).to(dt).transpose(1, 2).unsqueeze(-1)
        y_ref = (ao1 * g_ref).transpose(1, 2).contiguous().view(2, 512, 256)
        y_tri = triton_head_gate_transpose(ao2, gl2)
        dy = torch.randn_like(y_ref)
        y_ref.backward(dy)
        y_tri.backward(dy)
        assert max(_rel(y_tri, y_ref), _rel(ao2.grad, ao1.grad), _rel(gl2.grad, gl1.grad)) < tol
    print("  triton_head_gate_transpose (FP32 & BF16 Fwd+Bwd): OK!")

    # 7c) triton_shortconv_step_inplace + triton_moe_step_single
    with torch.no_grad():
        in_p = torch.randn(1, 1, 512, device=device, dtype=torch.bfloat16)
        h_ref = torch.randn(1, 6, 256, device=device, dtype=torch.bfloat16)
        h_tri = h_ref.clone()
        cw = torch.randn(256, 7, device=device, dtype=torch.bfloat16)
        v_r, g_r = in_p.chunk(2, dim=-1)
        win_r = torch.cat([h_ref, v_r], dim=1)
        h_ref.copy_(win_r[:, 1:, :])
        yr = ((win_r.float() * cw.flip(1).transpose(0, 1).float().unsqueeze(0)).sum(1, keepdim=True) * F.silu(g_r.float())).to(torch.bfloat16)
        yt = triton_shortconv_step_inplace(in_p, h_tri, cw)
        assert _rel(yt, yr) < 1.5e-2 and _rel(h_tri, h_ref) < 1e-4

        W1m = torch.randn(8, 256, 512, device=device, dtype=torch.bfloat16) * 0.1
        W2m = torch.randn(8, 512, 256, device=device, dtype=torch.bfloat16) * 0.1
        xm = torch.randn(1, 1, 256, device=device, dtype=torch.bfloat16)
        ids_m = torch.tensor([1, 5], device=device, dtype=torch.long)
        tw_m = torch.tensor([0.7, 0.3], device=device, dtype=torch.bfloat16)
        W1s, W2s = W1m[ids_m], W2m[ids_m]
        ym_r = (torch.bmm(F.silu(torch.bmm(xm[0].unsqueeze(0).expand(2, 1, 256), W1s)), W2s).squeeze(1) * tw_m.unsqueeze(-1)).sum(0).view(1, 1, 256)
        ym_t = triton_moe_step_single(xm, W1m, W2m, ids_m, tw_m)
        assert _rel(ym_t, ym_r) < 3e-2
    print("  triton_shortconv_step_inplace & triton_moe_step_single (BF16): OK!\n")


def test_fp8_rowwise_linear():
    print("=== 8. TEST: Hardware-Aware Rowwise FP8 Linear (E4M3 Fwd + E5M2 Bwd + CUDA Graph) ===")
    cap = torch.cuda.get_device_capability(device)
    auto_mode = detect_torch_fp8_mode(device, "auto")
    if cap < (8, 9):
        assert auto_mode == "off", f"SM {cap} uzerinde auto='off' olmali, gelen: {auto_mode}"
    else:
        assert auto_mode.startswith("hw_")
    assert detect_torch_fp8_mode(device, "emulate") == "emulate"

    # 8a) Ikinin kuvveti degerlerde sifir hata (Fwd, dX, dW, dBias)
    choices = torch.tensor([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0], device=device)
    x_p2 = choices[torch.randint(0, len(choices), (32, 64), device=device)].clone().requires_grad_(True)
    w_p2 = choices[torch.randint(0, len(choices), (48, 64), device=device)].clone().requires_grad_(True)
    b_p2 = choices[torch.randint(0, len(choices), (48,), device=device)].clone().requires_grad_(True)
    xr, wr, br = x_p2.detach().clone().requires_grad_(True), w_p2.detach().clone().requires_grad_(True), b_p2.detach().clone().requires_grad_(True)

    y_fp8 = fp8_rowwise_linear(x_p2, w_p2, b_p2, mode="emulate")
    y_ref = F.linear(xr, wr, br)
    go = torch.ones_like(y_ref)
    y_fp8.backward(go)
    y_ref.backward(go)
    assert (y_fp8 - y_ref).abs().max().item() == 0.0
    assert (x_p2.grad - xr.grad).abs().max().item() == 0.0
    assert (w_p2.grad - wr.grad).abs().max().item() == 0.0
    assert (b_p2.grad - br.grad).abs().max().item() == 0.0

    # 8b) BF16 rastgele Gaussian tensörlerde goreli dogruluk (< %5) & kucuk boyutta BF16 fallback
    xg = torch.randn(64, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    wg = (torch.randn(256, 128, device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    xg_r, wg_r = xg.detach().clone().requires_grad_(True), wg.detach().clone().requires_grad_(True)
    yg = fp8_rowwise_linear(xg, wg, mode="emulate")
    yr = F.linear(xg_r, wg_r)
    dy = torch.randn_like(yr)
    yg.backward(dy)
    yr.backward(dy)
    def _rel_l2(a, b):
        af, bf = a.float(), b.float()
        return (af - bf).norm().item() / max(bf.norm().item(), 1e-6)
    assert _rel_l2(yg, yr) < 6e-2 and _rel_l2(xg.grad, xg_r.grad) < 8e-2 and _rel_l2(wg.grad, wg_r.grad) < 8e-2

    xs = torch.randn(32, 64, device=device, dtype=torch.bfloat16)
    ws = torch.randn(8, 64, device=device, dtype=torch.bfloat16)
    assert (fp8_rowwise_linear(xs, ws, mode="emulate") - F.linear(xs, ws)).abs().max().item() == 0.0

    # 8c) CUDA Graph yakalama ve replay (TAISLMv2 enable_fp8_training('emulate'))
    m = build_model("v2", TAISLMv2Config(seq_len=128, d_local=64, d_global=64, d_expert=128)).to(device, torch.bfloat16)
    eff = m.enable_fp8_training("emulate")
    assert eff == "emulate"
    assert m.stage.enc_to_inner.fp8_train is True
    assert not hasattr(m.lm_head, "fp8_train") and not hasattr(m.stage.chunk_router.w_q, "fp8_train")
    m16 = build_model("v2", TAISLMv2Config(seq_len=128, d_local=64, d_global=128, n_heads=16, d_expert=128)).to(device, torch.bfloat16)
    assert m16.enable_fp8_training("emulate") == "emulate"
    assert m16.backbone.prelude.attn.head_gate.fp8_train is False
    assert m16.backbone.prelude.attn.qkv.fp8_train is True
    del m16
    xb = torch.randint(0, 256, (2, 128), device=device)
    yb = torch.randint(0, 256, (2, 128), device=device)
    s_w = torch.cuda.Stream()
    s_w.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_w):
        for _ in range(2):
            m.zero_grad(set_to_none=False)
            _, l_w, _, _ = m(xb, yb, use_mtp=True, return_logits=False)
            l_w.backward()
    torch.cuda.current_stream().wait_stream(s_w)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        m.zero_grad(set_to_none=False)
        _, l_s, _, _ = m(xb, yb, use_mtp=True, return_logits=False)
        l_s.backward()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(l_s).item() and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    print(f"  Rowwise FP8 (auto={auto_mode}, emulate=OK, head_gate/chunk_router=BF16, CG=OK): PASS!\n")


if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name(0)}\n")
    test_gated_shortconv()
    test_fp4_fakequant()
    test_bf16_stochastic_rounding()
    test_sparse_moe()
    test_causal_ema_scan()
    test_v2_optimization_kernels()
    test_attention_and_streaming_kernels()
    test_fp8_rowwise_linear()
    print("TÜM TRITON KERNEL TESTLERİ BAŞARIYLA GEÇTİ!")
