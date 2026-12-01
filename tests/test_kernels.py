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
    BF16SRAdamW,
)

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


if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name(0)}\n")
    test_gated_shortconv()
    test_fp4_fakequant()
    test_bf16_stochastic_rounding()
    test_sparse_moe()
    test_causal_ema_scan()
    print("TÜM TRITON KERNEL TESTLERİ BAŞARIYLA GEÇTİ!")
