"""
TAI-SLM JAX/TPU v6e Portu Doğrulama & PyTorch Parite Testi:
1. Primitif Paritesi: GatedShortConv, Causal EMA (associative_scan), Sparse MoE (ragged_dot + 0-uzman), BF16 SR.
2. Tam Model Sayısal Paritesi (FP32 < 1e-4): v1.1, v2 (1-Stage) ve v2 (2-Stage) + Nedensellik (0.00).
3. Eğitim İçi Katlama + Çift Yönlü Checkpoint Round-Trip (JAX .npz -> PyTorch strict=True, FP32 & BF16).
"""

import os
import sys
import time
import tempfile
import numpy as np
import torch
import torch.nn.functional as F
import jax
import jax.numpy as jnp

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tai_slm import build_model, TAISLMConfig, TAISLMv2Config
from tai_slm.jax_slm import (
    JaxV1Config,
    JaxV2Config,
    apply_jax_model,
    fold_params_and_opt,
    init_jax_model,
    init_muon_hybrid_state,
    jax_causal_ema_scan,
    jax_gated_shortconv,
    jax_sparse_moe,
    muon_hybrid_step,
    prefill_v2_jax,
    decode_step_v2_jax,
    generate_jax,
)
from tai_slm.ckpt_convert import (
    save_jax_checkpoint,
    load_jax_checkpoint,
    torch_to_jax_params,
    jax_to_torch_state_dict,
)


def _to_torch(arr) -> torch.Tensor:
    return torch.from_numpy(np.asarray(jax.device_get(arr)).copy())


def _pt_shortconv_ref(x, gate, w):
    K = w.size(1)
    x_pad = F.pad(x.transpose(1, 2), (K - 1, 0))
    c = F.conv1d(x_pad, w.flip(1).unsqueeze(1), groups=x.size(2)).transpose(1, 2)
    return c * F.silu(gate)


def _pt_ema_ref(x, p):
    B, M, _ = x.shape
    outs = [x[:, 0, :]]
    cur = x[:, 0, :]
    for m in range(1, M):
        pm = p[:, m].unsqueeze(-1)
        cur = pm * x[:, m, :] + (1.0 - pm) * cur
        outs.append(cur)
    return torch.stack(outs, dim=1)


def _pt_sparse_moe_ref(X, W1, W2, tids, tw, detach_input=True):
    N, D = X.shape
    E, _, H = W1.shape
    K = tids.shape[1]
    Xin = X.detach() if detach_input else X
    outSlots = torch.zeros(N, K, D, dtype=X.dtype)
    for k in range(K):
        for e in range(E):
            mask = tids[:, k] == e
            if mask.any():
                h = F.silu(Xin[mask] @ W1[e])
                outSlots[mask, k] = h @ W2[e]
    return (outSlots * tw.unsqueeze(-1)).sum(dim=1)


def test_primitives():
    print("=== 1. TEST: JAX Primitifleri vs PyTorch (FP32 / BF16) ===")
    torch.manual_seed(0)

    # 1a) Gated ShortConv Fwd + Bwd
    B, S, D, K = 4, 32, 64, 7
    x = torch.randn(B, S, D, requires_grad=True)
    g = torch.randn(B, S, D, requires_grad=True)
    w = (torch.randn(D, K) * 0.2).requires_grad_(True)
    dy = torch.randn(B, S, D)
    _pt_shortconv_ref(x, g, w).backward(dy)
    y_pt = _pt_shortconv_ref(x.detach(), g.detach(), w.detach())

    xj, gj, wj, dyj = [jnp.asarray(t.detach().numpy()) for t in (x, g, w, dy)]
    yj = jax_gated_shortconv(xj, gj, wj)
    dxj, dgj, dwj = jax.grad(
        lambda a, b, c: jnp.sum(jax_gated_shortconv(a, b, c) * dyj), argnums=(0, 1, 2)
    )(xj, gj, wj)

    e_sc = max(
        (y_pt - _to_torch(yj)).abs().max().item(),
        (x.grad - _to_torch(dxj)).abs().max().item(),
        (g.grad - _to_torch(dgj)).abs().max().item(),
        (w.grad - _to_torch(dwj)).abs().max().item(),
    )
    print(f"  GatedShortConv (k=7) max_err = {e_sc:.2e}")
    assert e_sc < 1e-4

    # 1b) Causal EMA (associative_scan) Fwd + Bwd
    B, M, D = 4, 64, 48
    xe = torch.randn(B, M, D, requires_grad=True)
    pe = (torch.rand(B, M) * 0.8 + 0.1).requires_grad_(True)
    dye = torch.randn(B, M, D)
    ye_pt = _pt_ema_ref(xe, pe)
    ye_pt.backward(dye)

    xej, pej, dyej = jnp.asarray(xe.detach().numpy()), jnp.asarray(pe.detach().numpy()), jnp.asarray(dye.numpy())
    yej = jax_causal_ema_scan(xej, pej)
    dxej, dpej = jax.grad(
        lambda a, b: jnp.sum(jax_causal_ema_scan(a, b) * dyej), argnums=(0, 1)
    )(xej, pej)
    e_ema = max(
        (ye_pt.detach() - _to_torch(yej)).abs().max().item(),
        (xe.grad - _to_torch(dxej)).abs().max().item(),
        (pe.grad - _to_torch(dpej)).abs().max().item(),
    )
    dp0 = float(jnp.max(jnp.abs(dpej[:, 0])))
    print(f"  CausalEMA (associative_scan) max_err = {e_ema:.2e}, dP[:,0] = {dp0:.1e}")
    assert e_ema < 1e-4 and dp0 == 0.0

    # 1c) Sparse MoE (ragged_dot + 0-token experts + detach dX=0)
    N, D, H, E, K_top = 48, 32, 64, 8, 2
    xm = torch.randn(N, D, requires_grad=True)
    W1 = (torch.randn(E, D, H) / np.sqrt(D)).requires_grad_(True)
    W2 = (torch.randn(E, H, D) / np.sqrt(H)).requires_grad_(True)
    # Bilerek bazı uzmanları (0 ve 7) 0 token ile bırak!
    tids = torch.randint(1, 7, (N, K_top))
    tw = F.softmax(torch.randn(N, K_top), dim=-1).requires_grad_(True)
    dym = torch.randn(N, D)
    ym_pt = _pt_sparse_moe_ref(xm, W1, W2, tids, tw, detach_input=True)
    ym_pt.backward(dym)
    assert xm.grad is None

    xmj = jnp.asarray(xm.detach().numpy())
    W1j, W2j = jnp.asarray(W1.detach().numpy()), jnp.asarray(W2.detach().numpy())
    tidsj, twj = jnp.asarray(tids.numpy(), dtype=jnp.int32), jnp.asarray(tw.detach().numpy())
    dymj = jnp.asarray(dym.numpy())

    ymj = jax_sparse_moe(xmj, W1j, W2j, tidsj, twj, detach_input=True)
    dxmj, dW1j, dW2j, dtwj = jax.grad(
        lambda x_, w1_, w2_, tw_: jnp.sum(jax_sparse_moe(x_, w1_, w2_, tidsj, tw_, detach_input=True) * dymj),
        argnums=(0, 1, 2, 3),
    )(xmj, W1j, W2j, twj)

    dxm_max = float(jnp.max(jnp.abs(dxmj)))
    e_moe = max(
        (ym_pt.detach() - _to_torch(ymj)).abs().max().item(),
        (W1.grad - _to_torch(dW1j)).abs().max().item(),
        (W2.grad - _to_torch(dW2j)).abs().max().item(),
        (tw.grad - _to_torch(dtwj)).abs().max().item(),
    )
    print(f"  SparseMoE (ragged_dot, 0-expert dahil) max_err = {e_moe:.2e}, dX = {dxm_max:.1e}")
    assert dxm_max == 0.0 and e_moe < 1e-4

    # 1d) Bit-Seviyesi BF16 Stochastic Rounding Kanıtı (500 x 2e-4 -> 0.9000)
    def _run_sr(use_sr: bool):
        p = {"emb": jnp.ones((4096,), dtype=jnp.bfloat16)}
        g_const = {"emb": jnp.ones((4096,), dtype=jnp.bfloat16)}
        st = init_muon_hybrid_state(p)
        k_rng = jax.random.PRNGKey(7)
        one = jnp.asarray(1.0, dtype=jnp.float32)

        @jax.jit
        def _step(pr, ost, k_in):
            return muon_hybrid_step(
                pr, g_const, ost, one, k_in,
                adam_lr=2e-4, weight_decay=0.0, use_sr=use_sr, grad_clip=1e6,
            )

        for _ in range(500):
            k_rng, sk = jax.random.split(k_rng)
            p, st = _step(p, st, sk)
        return float(jnp.mean(p["emb"].astype(jnp.float32)))

    m_off = _run_sr(False)
    m_on = _run_sr(True)
    print(f"  BF16 SR Testi (500 x 2e-4 -> 0.9000): SR=OFF {m_off:.4f} | SR=ON {m_on:.4f}\n")
    assert abs(m_off - 1.0) < 1e-4
    assert abs(m_on - 0.9) < 0.005


def test_full_model_parity():
    print("=== 2. TEST: Tam Model Sayısal Paritesi (PyTorch vs JAX: IEEE < 1e-4 & CUDA TF32 < 3e-3) + Nedensellik ===")
    torch.manual_seed(123)
    B, S = 2, 128
    idx_np = np.random.default_rng(1).integers(0, 256, size=(B, S), dtype=np.int64)
    tgt_np = np.random.default_rng(2).integers(0, 256, size=(B, S), dtype=np.int64)
    idx_cpu, tgt_cpu = torch.from_numpy(idx_np), torch.from_numpy(tgt_np)
    has_cuda = torch.cuda.is_available()
    idx_j, tgt_j = jnp.asarray(idx_np, dtype=jnp.int32), jnp.asarray(tgt_np, dtype=jnp.int32)

    cases = [
        ("v1", dict(vocab_size=256, seq_len=S, patch_size=16, d_local=64, d_global=64, n_heads=4, d_expert=128, num_experts=8, top_k=2, num_loops=2, mtp_depth=3)),
        ("v2_1stage", dict(vocab_size=256, seq_len=S, target_ratios=(4.0,), cap_factor=1.5, ratio_loss_weight=0.03, d_local=64, d_global=64, n_heads=4, d_expert=128, num_experts=8, top_k=2, num_loops=2, mtp_depth=3)),
        ("v2_2stage", dict(vocab_size=256, seq_len=S, target_ratios=(3.0, 4.0), cap_factor=1.5, ratio_loss_weight=0.03, d_local=64, d_global=64, n_heads=4, d_expert=128, num_experts=8, top_k=2, num_loops=2, mtp_depth=3)),
        ("v2_fold_pn", dict(vocab_size=256, seq_len=S, target_ratios=(4.0,), cap_factor=1.5, ratio_loss_weight=0.03, d_local=64, d_global=64, n_heads=4, d_expert=128, num_experts=8, top_k=2, num_loops=2, mtp_depth=3, use_post_norm=True, use_foldable_ffn=True)),
        ("v2_scaled", dict(vocab_size=256, seq_len=S, target_ratios=(2.0, 2.0), cap_factor=2.0, ratio_loss_weight=0.03, d_local=64, d_global=64, n_heads=8, n_kv_heads=2, use_qk_norm=True, rope_theta=500000.0, swa_window=16, num_core_layers=2, num_global_layers=4, d_expert=128, num_experts=8, top_k=2, num_loops=2, mtp_depth=3, use_post_norm=True, use_foldable_ffn=True)),
    ]

    for label, kw in cases:
        arch = "v1" if label == "v1" else "v2"
        pt_m = build_model(arch, **kw).to("cpu").eval()
        pt_m.set_fold_anneal(0.7)
        with torch.no_grad():
            pt_log, pt_tot, pt_main, _ = pt_m(idx_cpu, tgt_cpu, use_mtp=True)

        j_cfg = JaxV1Config(**kw) if arch == "v1" else JaxV2Config(**kw)
        j_params, j_state = torch_to_jax_params(arch, pt_m.state_dict(), j_cfg)
        j_log, j_tot, j_main, _ = apply_jax_model(arch, j_params, j_state, j_cfg, idx_j, tgt_j, alpha=0.7, use_mtp=True)

        err_log = (pt_log - _to_torch(j_log)).abs().max().item()
        err_main = abs(pt_main.item() - float(j_main))
        err_tot = abs(pt_tot.item() - float(j_tot))

        # Nedensellik kontrolü
        pos = 64 if label == "v1" else 67
        idx2 = idx_j.at[:, pos].set((idx_j[:, pos] + 13) % 256)
        j_log2, _, _, _ = apply_jax_model(arch, j_params, j_state, j_cfg, idx2, targets=None, alpha=0.7, use_mtp=False)
        caus_diff = float(jnp.max(jnp.abs(j_log[:, :pos, :] - j_log2[:, :pos, :])))

        cuda_str = ""
        assert err_log < 1e-4 and err_main < 1e-5 and err_tot < 1e-5 and caus_diff == 0.0
        if has_cuda:
            pt_m_cuda = pt_m.to("cuda")
            with torch.no_grad():
                pt_log_c, pt_tot_c, pt_main_c, _ = pt_m_cuda(idx_cpu.to("cuda"), tgt_cpu.to("cuda"), use_mtp=True)
            err_log_c = (pt_log_c.cpu() - _to_torch(j_log)).abs().max().item()
            err_main_c = abs(pt_main_c.item() - float(j_main))
            err_tot_c = abs(pt_tot_c.item() - float(j_tot))
            cuda_str = f" | cuda_tf32={err_log_c:.2e}"
            assert err_log_c < 3e-3 and err_main_c < 1e-4 and err_tot_c < 1e-4

        print(f"  {label:10s} | cpu_ieee={err_log:.2e} (main={err_main:.2e}, tot={err_tot:.2e}){cuda_str} | causality={caus_diff:.1e}")
    print()


def test_fold_and_checkpoint_roundtrip():
    print("=== 3. TEST: JAX 3->2 Katlama & Çift Yönlü Checkpoint (.npz -> PyTorch strict=True) ===")
    pt_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx_np = np.random.default_rng(9).integers(0, 256, size=(2, 128), dtype=np.int32)
    idx_j = jnp.asarray(idx_np)
    idx_pt = torch.from_numpy(idx_np.astype(np.int64)).to(pt_dev)

    for label, arch, kw in [
        ("v1", "v1", dict(vocab_size=256, seq_len=128, patch_size=16, d_local=64, d_global=64, n_heads=4, d_expert=128)),
        ("v2_2l_pn", "v2", dict(vocab_size=256, seq_len=128, target_ratios=(3.0, 4.0), d_local=64, d_global=64, n_heads=4, d_expert=128)),
        ("v2_3l_pn", "v2", dict(vocab_size=256, seq_len=128, target_ratios=(3.0, 4.0), d_local=64, d_global=64, n_heads=4, d_expert=128, use_post_norm=True, use_foldable_ffn=True)),
        ("v2_scaled", "v2", dict(vocab_size=256, seq_len=128, target_ratios=(2.0, 2.0), cap_factor=2.0, d_local=64, d_global=64, n_heads=8, n_kv_heads=2, use_qk_norm=True, rope_theta=500000.0, swa_window=16, num_core_layers=2, num_global_layers=4, d_expert=128, use_post_norm=True, use_foldable_ffn=True)),
    ]:
        with tempfile.TemporaryDirectory() as td:
            # FP32 tam kesin katlama kontrolü + BF16 roundtrip kontrolü
            for dt_name, j_dt, pt_dt, fold_tol, rt_tol in [
                ("FP32", jnp.float32, torch.float32, 1e-4, 3e-3 if pt_dev.type == "cuda" else 1e-4),
                ("BF16", jnp.bfloat16, torch.bfloat16, 0.25, 0.25),
            ]:
                (params, state), cfg = init_jax_model(arch, kw, jax.random.PRNGKey(0), dtype=j_dt)
                opt_state = init_muon_hybrid_state(params)

                log_before, _, _, _ = apply_jax_model(arch, params, state, cfg, idx_j, targets=None, alpha=0.0, use_mtp=False)
                folded_p, folded_opt = fold_params_and_opt(params, opt_state)
                log_after, _, _, _ = apply_jax_model(arch, folded_p, state, cfg, idx_j, targets=None, alpha=0.0, use_mtp=False)
                fold_err = float(jnp.max(jnp.abs(log_before.astype(jnp.float32) - log_after.astype(jnp.float32))))

                npz_path = os.path.join(td, f"{label}_{dt_name}.npz")
                save_jax_checkpoint(npz_path, arch=arch, cfg=cfg, params=folded_p, state=state, folded=True, dataset="tiny")
                loaded = load_jax_checkpoint(npz_path)

                sd_pt = jax_to_torch_state_dict(loaded["arch"], loaded["params"], loaded["state"], loaded["config"])
                pt_m = build_model(arch, loaded["config"].to_dict()).to(device=pt_dev, dtype=pt_dt)
                pt_m.set_fold_anneal(0.0)
                pt_m.fold_all()
                pt_m.load_state_dict(sd_pt, strict=True)
                pt_m.eval()

                # Ağırlık bit-birebir yuvarlama-döngüsü (exact 0.0 diff) kontrolü
                sd_ref = jax_to_torch_state_dict(arch, folded_p, state, cfg)
                w_max_diff = 0.0
                for k_sd, t_reloaded in pt_m.state_dict().items():
                    t_exp = sd_ref[k_sd]
                    if t_exp.dtype == torch.bfloat16:
                        d_bit = (t_reloaded.cpu().view(torch.uint16).to(torch.int32) - t_exp.cpu().view(torch.uint16).to(torch.int32)).abs().max().item()
                        w_max_diff = max(w_max_diff, float(d_bit))
                    else:
                        w_max_diff = max(w_max_diff, (t_reloaded.cpu() - t_exp.cpu()).abs().max().item())
                assert w_max_diff == 0.0, f"Ağırlık round-trip bit farkı: {w_max_diff}"

                with torch.no_grad():
                    pt_out, _, _, _ = pt_m(idx_pt, targets=None, use_mtp=False)
                roundtrip_err = (pt_out.cpu().float() - _to_torch(log_after.astype(jnp.float32))).abs().max().item()
                print(f"  {label:8s} [{dt_name}] | w_diff={w_max_diff:.1e} | JAX FoldErr={fold_err:.2e} | NPZ->PyTorch(strict=True) err={roundtrip_err:.2e}")
                assert fold_err < fold_tol and roundtrip_err < rt_tol
                assert folded_opt["step"] == 0
    print()


def _count_jax_kv_bytes(tree) -> int:
    total = 0
    if isinstance(tree, dict):
        for k, v in tree.items():
            if k in ("k", "v") and hasattr(v, "nbytes"):
                total += int(v.nbytes)
            else:
                total += _count_jax_kv_bytes(v)
    elif isinstance(tree, (list, tuple)):
        for item in tree:
            total += _count_jax_kv_bytes(item)
    return total


def test_v2_jax_streaming_cache():
    print("=== 4. TEST: JAX v2 Olay-Güdümlü Akışkan Önbellek (jax.lax.cond, FP32 < 1e-4) ===")
    seq_len = 256
    prefill_len = 64
    idx_np = np.random.default_rng(77).integers(0, 256, size=(1, seq_len), dtype=np.int32)
    idx_j = jnp.asarray(idx_np)

    configs = [
        ("v2_1stage", dict(vocab_size=256, seq_len=seq_len, target_ratios=(4.0,), cap_factor=2.5, d_local=64, d_global=64, n_heads=4, d_expert=128, num_experts=8, top_k=2, num_loops=2, chunk_mtp_weight=0.0)),
        ("v2_2stage", dict(vocab_size=256, seq_len=seq_len, target_ratios=(2.0, 2.0), cap_factor=3.5, d_local=64, d_global=64, n_heads=4, d_expert=128, num_experts=8, top_k=2, num_loops=2, chunk_mtp_weight=0.0)),
        ("v2_1st_gqa", dict(vocab_size=256, seq_len=seq_len, target_ratios=(4.0,), cap_factor=2.5, d_local=64, d_global=64, n_heads=8, n_kv_heads=2, use_qk_norm=True, rope_theta=500000.0, swa_window=16, num_core_layers=2, num_global_layers=4, d_expert=128, num_experts=8, top_k=2, num_loops=2, chunk_mtp_weight=0.0)),
        ("v2_2st_gqa", dict(vocab_size=256, seq_len=seq_len, target_ratios=(2.0, 2.0), cap_factor=3.5, d_local=64, d_global=64, n_heads=8, n_kv_heads=2, use_qk_norm=True, rope_theta=500000.0, swa_window=16, num_core_layers=2, num_global_layers=4, d_expert=128, num_experts=8, top_k=2, num_loops=2, chunk_mtp_weight=0.0)),
    ]

    modes = [
        ("2L-PreNorm", {}, False),
        ("3L-PN", {"use_post_norm": True, "use_foldable_ffn": True}, False),
        ("F-PN", {"use_post_norm": True, "use_foldable_ffn": True}, True),
    ]
    for label, kw in configs:
        for fold_tag, extra_kw, folded in modes:
            cfg_kw = dict(kw, **extra_kw)
            (params, state), cfg = init_jax_model("v2", cfg_kw, jax.random.PRNGKey(42), dtype=jnp.float32)
            alpha_val = 0.0 if (folded or not cfg.use_foldable_ffn) else 0.7
            if folded:
                params, _ = fold_params_and_opt(params, None)

            par_logits, _, _, _ = apply_jax_model(
                "v2", params, state, cfg, idx_j, targets=None, alpha=alpha_val, use_mtp=False
            )

            pre_logits, cache = prefill_v2_jax(params, state, cfg, idx_j[:, :prefill_len], alpha=alpha_val)

            @jax.jit
            def _jit_step(p, s, tok, c):
                return decode_step_v2_jax(p, s, cfg, tok, c, alpha=alpha_val)

            steps = [pre_logits]
            for t in range(prefill_len, seq_len):
                step_log, cache = _jit_step(params, state, idx_j[:, t : t + 1], cache)
                steps.append(step_log)
            stream_logits = jnp.concatenate(steps, axis=1)

            max_err = float(jnp.max(jnp.abs(par_logits - stream_logits)))
            tot_b = int(cache["total_steps"])
            bnd_b = int(cache["boundary_steps"])
            skip_pct = (1.0 - bnd_b / max(1, tot_b)) * 100.0
            inner_c = cache["inner"]
            while isinstance(inner_c, dict) and "inner" in inner_c:
                inner_c = inner_c["inner"]
            chunks_executed = int(inner_c["prelude"]["pos"])
            print(
                f"  {label:10s} [{fold_tag}] | max_err={max_err:.2e} | "
                f"global_chunks={chunks_executed} (SWA>32={'EVET' if chunks_executed > 32 else 'HAYIR'}) | skip={skip_pct:.1f}%"
            )
            assert chunks_executed > 32, f"SWA halka tamponu test edilemedi: global_chunks={chunks_executed} <= 32"
            assert max_err < 1e-4, f"JAX streaming parite hatası >= 1e-4: {max_err}"

    # JAX 4:1 GQA Global KV Cache bellek tasarrufu kontrolü
    (p_mha, s_mha), cfg_mha = init_jax_model(
        "v2", dict(vocab_size=256, seq_len=256, target_ratios=(4.0,), cap_factor=2.5, d_local=64, d_global=64, n_heads=8, n_kv_heads=8, swa_window=16, num_core_layers=2, num_global_layers=4, d_expert=128, chunk_mtp_weight=0.0), jax.random.PRNGKey(5), dtype=jnp.float32
    )
    (p_gqa, s_gqa), cfg_gqa = init_jax_model(
        "v2", dict(vocab_size=256, seq_len=256, target_ratios=(4.0,), cap_factor=2.5, d_local=64, d_global=64, n_heads=8, n_kv_heads=2, swa_window=16, num_core_layers=2, num_global_layers=4, d_expert=128, chunk_mtp_weight=0.0), jax.random.PRNGKey(5), dtype=jnp.float32
    )
    _, cm_j = prefill_v2_jax(p_mha, s_mha, cfg_mha, idx_j[:, :prefill_len], alpha=0.0)
    _, cg_j = prefill_v2_jax(p_gqa, s_gqa, cfg_gqa, idx_j[:, :prefill_len], alpha=0.0)
    jax_kv_mha = _count_jax_kv_bytes(cm_j["inner"])
    jax_kv_gqa = _count_jax_kv_bytes(cg_j["inner"])
    assert jax_kv_mha == 4 * jax_kv_gqa, f"JAX GQA KV tasarrufu 4x değil: {jax_kv_mha} vs {jax_kv_gqa}"
    print(f"  JAX GQA Global KV Cache Tasarrufu (8:2): MHA={jax_kv_mha/1024:.1f} KB vs GQA={jax_kv_gqa/1024:.1f} KB ({jax_kv_mha/jax_kv_gqa:.2f}x)")

    # Hız & generate_jax(..., use_cache=True vs False) testi (48 vs 16 yeni byte karşılaştırmalı B/s)
    (params_b, state_b), cfg_b = init_jax_model(
        "v2",
        dict(vocab_size=256, seq_len=128, target_ratios=(4.0,), cap_factor=2.5, d_local=64, d_global=64, n_heads=4, d_expert=128, chunk_mtp_weight=0.0),
        jax.random.PRNGKey(0),
        dtype=jnp.float32,
    )
    params_b, _ = fold_params_and_opt(params_b, None)
    prompt = jnp.asarray([list(b"Once upon a time, there was a ")], dtype=jnp.int32)
    # Kısa JIT warmup
    _ = generate_jax("v2", params_b, state_b, cfg_b, prompt, jax.random.PRNGKey(1), max_new_bytes=2, use_cache=True)
    _ = generate_jax("v2", params_b, state_b, cfg_b, prompt, jax.random.PRNGKey(1), max_new_bytes=2, use_cache=False)

    t0 = time.perf_counter()
    out_c = generate_jax("v2", params_b, state_b, cfg_b, prompt, jax.random.PRNGKey(2), max_new_bytes=48, use_cache=True)
    jax.block_until_ready(out_c)
    dt_c = time.perf_counter() - t0

    t0 = time.perf_counter()
    out_nc = generate_jax("v2", params_b, state_b, cfg_b, prompt, jax.random.PRNGKey(2), max_new_bytes=16, use_cache=False)
    jax.block_until_ready(out_nc)
    dt_nc = time.perf_counter() - t0

    bps_c, bps_nc = 48.0 / dt_c, 16.0 / dt_nc
    assert out_c.shape == (1, prompt.shape[1] + 48) and out_nc.shape == (1, prompt.shape[1] + 16)
    print(f"  generate_jax (v2): Recompute={bps_nc:.1f} B/s ({dt_nc:.2f}s/16B) | StreamCache={bps_c:.1f} B/s ({dt_c:.2f}s/48B) [{bps_c/bps_nc:.1f}x]")
    print()


def test_grad_checkpoint_and_long_jax():
    print("=== 5. TEST: Activation Checkpointing Gradyan Paritesi (PyTorch & JAX) + JAX 2-Stage 4096B JIT ===")
    rng = np.random.default_rng(101)
    idx_np = rng.integers(0, 256, size=(2, 128), dtype=np.int64)
    tgt_np = rng.integers(0, 256, size=(2, 128), dtype=np.int64)
    idx_pt, tgt_pt = torch.from_numpy(idx_np), torch.from_numpy(tgt_np)

    # 5a) PyTorch grad_checkpoint=False vs True birebir gradyan paritesi
    base_kw = dict(
        vocab_size=256, seq_len=128, target_ratios=(2.0, 2.0), cap_factor=2.0,
        d_local=64, d_global=64, n_heads=8, n_kv_heads=2, use_qk_norm=True,
        rope_theta=500000.0, swa_window=16, num_core_layers=2, num_global_layers=4,
        d_expert=128, num_experts=8, top_k=2, num_loops=2, mtp_depth=3,
        use_post_norm=True, use_foldable_ffn=True, use_cross_pass_gate=True,
        grad_checkpoint=False,
    )
    torch.manual_seed(321)
    m_ref = build_model("v2", dict(base_kw, grad_checkpoint=False)).to("cpu", torch.float32)
    m_chk = build_model("v2", dict(base_kw, grad_checkpoint=True)).to("cpu", torch.float32)
    m_chk.load_state_dict({k: v.clone() for k, v in m_ref.state_dict().items()}, strict=True)
    m_ref.set_fold_anneal(0.7)
    m_chk.set_fold_anneal(0.7)
    m_ref.train()
    m_chk.train()

    _, l_ref, _, _ = m_ref(idx_pt, tgt_pt, use_mtp=True)
    l_ref.backward()
    _, l_chk, _, _ = m_chk(idx_pt, tgt_pt, use_mtp=True)
    l_chk.backward()

    pt_loss_diff = abs(l_ref.item() - l_chk.item())
    pt_grad_max = 0.0
    n_pt_grads = 0
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_chk.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None, f"Eksik grad: {n1}"
        n_pt_grads += 1
        d = (p1.grad - p2.grad).abs().max().item()
        pt_grad_max = max(pt_grad_max, d)
    m_ref.set_grad_checkpoint(True)
    assert m_ref.config.grad_checkpoint is True
    m_ref.set_grad_checkpoint(False)
    print(f"  PyTorch GradCkpt Parite ({n_pt_grads} param): loss_diff={pt_loss_diff:.2e} | max_grad_diff={pt_grad_max:.2e}")
    assert pt_loss_diff < 1e-6 and pt_grad_max < 1e-5

    # 5b) JAX jax.checkpoint False vs True birebir gradyan paritesi
    j_cfg_off = JaxV2Config(**base_kw)
    j_cfg_on = JaxV2Config(**dict(base_kw, grad_checkpoint=True))
    j_params, j_state = torch_to_jax_params("v2", m_ref.state_dict(), j_cfg_off)
    idx_j = jnp.asarray(idx_np, dtype=jnp.int32)
    tgt_j = jnp.asarray(tgt_np, dtype=jnp.int32)

    def _loss_fn(p, cfg_obj):
        _, tot, _, aux = apply_jax_model("v2", p, j_state, cfg_obj, idx_j, tgt_j, alpha=0.7, use_mtp=True)
        return tot, aux

    (j_l_off, _), g_off = jax.value_and_grad(lambda p: _loss_fn(p, j_cfg_off), has_aux=True)(j_params)
    (j_l_on, _), g_on = jax.value_and_grad(lambda p: _loss_fn(p, j_cfg_on), has_aux=True)(j_params)
    j_loss_diff = abs(float(j_l_off) - float(j_l_on))
    j_grad_diffs = [
        float(jnp.max(jnp.abs(a - b)))
        for a, b in zip(jax.tree_util.tree_leaves(g_off), jax.tree_util.tree_leaves(g_on))
    ]
    j_grad_max = max(j_grad_diffs)
    print(f"  JAX GradCkpt Parite ({len(j_grad_diffs)} leaf): loss_diff={j_loss_diff:.2e} | max_grad_diff={j_grad_max:.2e}")
    assert j_loss_diff < 1e-6 and j_grad_max < 1e-5

    # 5c) JAX 2-Stage 4096B JIT Smoke Test (GQA + QK-Norm + 2xCore/4xGlobal + grad_checkpoint)
    (p4k, s4k), cfg4k = init_jax_model(
        "v2",
        dict(
            vocab_size=256, seq_len=4096, target_ratios=(4.0, 2.0), cap_factor=1.5,
            d_local=64, d_global=64, n_heads=4, n_kv_heads=2, use_qk_norm=True,
            rope_theta=500000.0, swa_window=64, num_core_layers=2, num_global_layers=4,
            d_expert=128, num_experts=8, top_k=2, num_loops=2, mtp_depth=2,
            chunk_mtp_weight=0.1, chunk_mtp_horizons=2, chunk_mtp_bytes=4,
            use_post_norm=True, use_foldable_ffn=True, grad_checkpoint=True,
        ),
        jax.random.PRNGKey(99),
        dtype=jnp.bfloat16,
    )
    x4k = jnp.asarray(rng.integers(0, 256, size=(1, 4096), dtype=np.int32))
    y4k = jnp.asarray(rng.integers(0, 256, size=(1, 4096), dtype=np.int32))

    @jax.jit
    def _step_4k(p):
        def _f(pr):
            _, tot, main_l, aux = apply_jax_model("v2", pr, s4k, cfg4k, x4k, y4k, alpha=0.5, use_mtp=True)
            return tot, (main_l, aux)
        (tot_l, (ml, aux)), gr = jax.value_and_grad(_f, has_aux=True)(p)
        return ml, tot_l, aux["all_expert_loads"], gr

    ml_4k, tot_4k, loads_4k, gr_4k = _step_4k(p4k)
    jax.block_until_ready(tot_4k)
    all_finite = all(bool(jnp.all(jnp.isfinite(lf))) for lf in jax.tree_util.tree_leaves(gr_4k))
    assert jnp.isfinite(ml_4k) and jnp.isfinite(tot_4k) and all_finite
    assert tuple(loads_4k.shape) == (2, 8)
    print(f"  JAX 2-Stage 4096B JIT Smoke: OK! (main={float(ml_4k):.4f}, tot={float(tot_4k):.4f}, loads_shape={tuple(loads_4k.shape)})")
    print("\nTÜM JAX PARİTE, STREAMING CACHE VE CHECKPOINT TESTLERİ BAŞARIYLA GEÇTİ!")


if __name__ == "__main__":
    test_primitives()
    test_full_model_parity()
    test_fold_and_checkpoint_roundtrip()
    test_v2_jax_streaming_cache()
    test_grad_checkpoint_and_long_jax()
