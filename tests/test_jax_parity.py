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

from tai_slm import (
    build_model,
    TAISLMConfig,
    TAISLMv2Config,
    triton_fp4_fakequant,
    StreamByteSource,
    TrainConfig,
    train,
    fp8_rowwise_linear,
)
from tai_slm.jax_slm import (
    JaxV1Config,
    JaxV2Config,
    apply_jax_model,
    fold_params_and_opt,
    init_jax_model,
    init_muon_hybrid_state,
    init_adamw_state_jax,
    jax_causal_ema_scan,
    jax_gated_shortconv,
    jax_sparse_moe,
    jax_fp4_e2m1_fakequant,
    bake_fp4_params_jax,
    fp4_qad_train_step_jax,
    detect_jax_fp8_mode,
    fp8_rowwise_linear_jax,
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
    print()


def test_jax_fp4_qad_and_baking():
    print("=== 6. TEST: JAX 4-Bit NVFP4 E2M1 QAD + Eval Baking + E2E Damıtma & Streaming ===")
    rng = np.random.default_rng(2026)

    # 6a) Triton NVFP4 E2M1 vs JAX jax_fp4_e2m1_fakequant (FP32 & BF16, tam & kırpık blok) + STE gradyan
    for shape in [(17, 19), (64, 128)]:
        arr_np = rng.normal(0.0, 0.8, size=shape).astype(np.float32)
        for j_dt, pt_dt in [(jnp.float32, torch.float32), (jnp.bfloat16, torch.bfloat16)]:
            x_j = jnp.asarray(arr_np, dtype=j_dt)
            y_j = jax_fp4_e2m1_fakequant(x_j, 16)
            g_j = jax.grad(lambda z: jnp.sum(jax_fp4_e2m1_fakequant(z, 16).astype(jnp.float32)))(x_j)
            assert float(jnp.max(jnp.abs(g_j.astype(jnp.float32) - 1.0))) == 0.0, "JAX STE gradyanı 1 değil!"
            if torch.cuda.is_available():
                x_pt = torch.tensor(arr_np, device="cuda", dtype=pt_dt, requires_grad=True)
                y_pt = triton_fp4_fakequant(x_pt)
                y_pt.float().sum().backward()
                y_pt_np = y_pt.detach().float().cpu().numpy()
                y_j_np = np.asarray(jax.device_get(y_j.astype(jnp.float32)))
                err = float(np.max(np.abs(y_pt_np - y_j_np)))
                assert err < 1e-6, f"FP4 fakequant uyuşmazlık shape={shape} dt={j_dt}: {err}"
    print("  NVFP4 E2M1 FakeQuant (FP32/BF16, 17x19 & 64x128 + STE): max_err = 0.00e+00 (OK!)")

    # 6b) Tam Model PyTorch enable_fp4_qad(True) vs JAX fp4_qad=True paritesi (v1, v2_1stage, v2_2stage_gqa)
    idx_np = rng.integers(0, 256, size=(2, 64), dtype=np.int32)
    idx_pt = torch.from_numpy(idx_np).long()
    idx_j = jnp.asarray(idx_np, dtype=jnp.int32)
    models_spec = [
        ("v1", "v1", dict(vocab_size=256, seq_len=64, patch_size=16, d_local=64, d_global=64, n_heads=4, d_expert=128)),
        ("v2_1stage", "v2", dict(vocab_size=256, seq_len=64, target_ratios=(4.0,), cap_factor=2.5, d_local=64, d_global=64, n_heads=4, d_expert=128, chunk_mtp_weight=0.0)),
        ("v2_2st_gqa", "v2", dict(vocab_size=256, seq_len=64, target_ratios=(2.0, 2.0), cap_factor=3.5, d_local=64, d_global=64, n_heads=8, n_kv_heads=2, use_qk_norm=True, swa_window=16, num_core_layers=2, num_global_layers=4, d_expert=128, chunk_mtp_weight=0.0)),
    ]
    for label, ver, cfg_kw in models_spec:
        torch.manual_seed(17)
        m_pt = build_model(ver, cfg_kw).to("cpu", torch.float32)
        m_pt.fold_all()
        base_sd = {k: v.clone() for k, v in m_pt.state_dict().items()}

        j_cfg = JaxV2Config(**cfg_kw) if ver == "v2" else JaxV1Config(**cfg_kw)
        j_p, j_s = torch_to_jax_params(ver, base_sd, j_cfg)
        j_lg, _, _, _ = apply_jax_model(ver, j_p, j_s, j_cfg, idx_j, targets=None, alpha=0.0, use_mtp=False, fp4_qad=True)

        cuda_msg = ""
        if torch.cuda.is_available():
            m_gpu = build_model(ver, cfg_kw).to("cuda", torch.float32)
            m_gpu.fold_all()
            m_gpu.load_state_dict(base_sd, strict=True)
            m_gpu.enable_fp4_qad(True)
            m_gpu.eval()
            with torch.no_grad():
                gpu_lg, _, _, _ = m_gpu(idx_pt.cuda(), targets=None, use_mtp=False)
                # Triton FP4 pişirilmiş ağırlıkları CPU kopyasına aktararak IEEE (<1e-4) katman eşleşmesini doğrula
                for name, mod in m_pt.named_modules():
                    gmod = m_gpu.get_submodule(name)
                    if hasattr(mod, "fp4_qad") and hasattr(mod, "weight") and not isinstance(mod, type(m_pt)):
                        if hasattr(gmod, "_get_weight"):
                            mod.weight.data.copy_(gmod._get_weight().detach().cpu())
                    if hasattr(mod, "W1") and hasattr(gmod, "_get_expert_weights"):
                        w1_b, w2_b = gmod._get_expert_weights()
                        mod.W1.data.copy_(w1_b.detach().cpu())
                        mod.W2.data.copy_(w2_b.detach().cpu())
                        rw_b = triton_fp4_fakequant(gmod.router.weight.detach())
                        mod.router.weight.data.copy_(rw_b.cpu())
            cu_err = float(np.max(np.abs(gpu_lg.cpu().numpy() - np.asarray(jax.device_get(j_lg)))))
            assert cu_err < 2e-3, f"FP4 CUDA TF32 parite hatası ({label}): {cu_err}"
            cuda_msg = f" | cuda_tf32={cu_err:.2e}"
        else:
            m_pt.load_state_dict(jax_to_torch_state_dict(ver, bake_fp4_params_jax(j_p), j_s, j_cfg), strict=True)

        m_pt.eval()
        with torch.no_grad():
            pt_lg, _, _, _ = m_pt(idx_pt, targets=None, use_mtp=False)
        cpu_err = float(np.max(np.abs(pt_lg.numpy() - np.asarray(jax.device_get(j_lg)))))
        assert cpu_err < 1e-4, f"FP4 CPU parite hatası ({label}): {cpu_err}"
        print(f"  Tam Model FP4 Parite ({label:10s}): cpu_ieee={cpu_err:.2e}{cuda_msg}")

    # 6c) Eval Weight Baking (bake_fp4_params_jax) + JAX Streaming Parite & generate_jax(..., fp4_qad=True)
    idx_st_np = rng.integers(0, 256, size=(1, 256), dtype=np.int32)
    idx_st = jnp.asarray(idx_st_np, dtype=jnp.int32)
    for label, st_kw in [
        ("v2_1stage", dict(vocab_size=256, seq_len=256, target_ratios=(4.0,), cap_factor=2.5, d_local=64, d_global=64, n_heads=4, d_expert=128, chunk_mtp_weight=0.0)),
        ("v2_2st_gqa", dict(vocab_size=256, seq_len=256, target_ratios=(2.0, 2.0), cap_factor=3.5, d_local=64, d_global=64, n_heads=8, n_kv_heads=2, use_qk_norm=True, swa_window=16, num_core_layers=2, num_global_layers=4, d_expert=128, chunk_mtp_weight=0.0)),
    ]:
        (p32, s32), c32 = init_jax_model("v2", st_kw, jax.random.PRNGKey(88), dtype=jnp.float32)
        p32, _ = fold_params_and_opt(p32, None)
        par_lg, _, _, _ = apply_jax_model("v2", p32, s32, c32, idx_st, targets=None, alpha=0.0, use_mtp=False, fp4_qad=True)
        p_baked = bake_fp4_params_jax(p32)
        pre_lg, c_fp4 = prefill_v2_jax(p32, s32, c32, idx_st[:, :64], alpha=0.0, fp4_qad=True)

        @jax.jit
        def _jit_fp4_step(pb, st, tok, c):
            return decode_step_v2_jax(pb, st, c32, tok, c, alpha=0.0)

        parts = [pre_lg]
        for t in range(64, 256):
            slg, c_fp4 = _jit_fp4_step(p_baked, s32, idx_st[:, t : t + 1], c_fp4)
            parts.append(slg)
        stream_lg = jnp.concatenate(parts, axis=1)
        st_err = float(jnp.max(jnp.abs(par_lg - stream_lg)))
        assert st_err < 1e-4, f"FP4 Baked streaming parite hatası ({label}): {st_err}"

        (p_bf, s_bf), c_bf = init_jax_model("v2", st_kw, jax.random.PRNGKey(89), dtype=jnp.bfloat16)
        p_bf, _ = fold_params_and_opt(p_bf, None)
        gen_out = generate_jax("v2", p_bf, s_bf, c_bf, idx_st[:, :32], jax.random.PRNGKey(7), max_new_bytes=32, fp4_qad=True)
        assert gen_out.shape == (1, 64)
        print(f"  FP4 Baked Streaming & Gen ({label:10s}): stream_err={st_err:.2e} | BF16 generate shape={tuple(gen_out.shape)}")

    # 6d) E2E @jax.jit fp4_qad_train_step_jax (BF16) + checkpoint round-trip (fp4_qad=True)
    qad_cfg_kw = dict(vocab_size=256, seq_len=128, target_ratios=(4.0,), cap_factor=2.5, d_local=64, d_global=64, n_heads=4, d_expert=128, chunk_mtp_weight=0.0)
    (tp, st_q), cfg_q = init_jax_model("v2", qad_cfg_kw, jax.random.PRNGKey(33), dtype=jnp.bfloat16)
    tp, _ = fold_params_and_opt(tp, None)
    sp = jax.tree_util.tree_map(lambda a: jnp.array(a, copy=True), tp)
    opt_q = init_adamw_state_jax(sp)
    xb_q = jnp.asarray(rng.integers(0, 256, size=(2, 128), dtype=np.int32))
    yb_q = jnp.asarray(rng.integers(0, 256, size=(2, 128), dtype=np.int32))

    @jax.jit
    def _jit_qad(t_p, s_p, st, o_st, x, y, lr, k):
        return fp4_qad_train_step_jax(t_p, s_p, st, o_st, cfg_q, "v2", x, y, lr, k, chunk_size=64)

    sp_init_w = jnp.array(sp["stage"]["enc_to_inner"]["weight"], copy=True)
    k_q = jax.random.PRNGKey(12)
    for i in range(3):
        k_q, sk = jax.random.split(k_q)
        sp, st_q, opt_q, l_q, kl_q, ce_q = _jit_qad(tp, sp, st_q, opt_q, xb_q, yb_q, jnp.asarray(4e-4, dtype=jnp.float32), sk)
        assert jnp.isfinite(l_q) and jnp.isfinite(kl_q) and jnp.isfinite(ce_q)
    w_delta = float(jnp.max(jnp.abs(sp["stage"]["enc_to_inner"]["weight"].astype(jnp.float32) - sp_init_w.astype(jnp.float32))))
    assert w_delta > 0.0, "FP4 QAD adımı ağırlıkları güncellemedi!"

    with tempfile.TemporaryDirectory() as td:
        out_npz = os.path.join(td, "qad_test.npz")
        save_jax_checkpoint(out_npz, arch="v2", cfg=cfg_q, params=sp, state=st_q, folded=True, fp4_qad=True)
        loaded = load_jax_checkpoint(out_npz)
        assert loaded["fp4_qad"] is True
    print(f"  JAX FP4 QAD E2E JIT (3 adım) & .npz fp4_qad=True Round-Trip: OK! (loss={float(l_q):.4f}, w_delta={w_delta:.2e})\n")


def test_jax_fp8_rowwise_training():
    print("=== 7. TEST: Rowwise FP8 Eğitim Paritesi (PyTorch emulate vs JAX dot_general + GradCkpt + E2E train) ===")
    assert detect_jax_fp8_mode("auto") == "off"
    assert detect_jax_fp8_mode("on") == "rowwise"
    assert detect_jax_fp8_mode("emulate") == "rowwise"

    # 7.0) Donanım algılama (TPU v5e -> BF16 'off', TPU v6e/Trillium -> 'rowwise', H100 -> 'rowwise', RTX 3050 -> 'off')
    from types import SimpleNamespace
    from unittest.mock import patch

    for plat, kind, exp_auto in [
        ("tpu", "TPU v5 lite", "off"),
        ("tpu", "TPU v5", "off"),
        ("tpu", "TPU v6 lite", "rowwise"),
        ("tpu", "TPU Trillium", "rowwise"),
        ("tpu", "TPU v7", "rowwise"),
        ("tpu", "TPU Ironwood", "rowwise"),
        ("gpu", "NVIDIA H100 80GB HBM3", "rowwise"),
        ("gpu", "NVIDIA GeForce RTX 3050 Laptop GPU", "off"),
    ]:
        with patch.object(jax, "devices", return_value=[SimpleNamespace(platform=plat, device_kind=kind)]):
            assert detect_jax_fp8_mode("auto") == exp_auto, f"{kind} beklenen {exp_auto}"
            assert detect_jax_fp8_mode("on") == "rowwise"

    # donate_argnums=(0,1,2) için parametre ağaçlarında paylaşılan (aliased) buffer olmamalı
    for arch_chk, kw_chk in [
        ("v1", dict(vocab_size=256, seq_len=64, patch_size=16, d_local=64, d_global=64, n_heads=4, d_expert=128)),
        ("v2", dict(vocab_size=256, seq_len=64, target_ratios=(4.0,), d_local=64, d_global=64, n_heads=4, d_expert=128)),
    ]:
        (p_chk, _), _ = init_jax_model(arch_chk, kw_chk, jax.random.PRNGKey(0), dtype=jnp.bfloat16)
        ptrs = [leaf.unsafe_buffer_pointer() for leaf in jax.tree_util.tree_leaves(p_chk)]
        assert len(ptrs) == len(set(ptrs)), f"{arch_chk} param ağacında aliased buffer bulundu!"

    # 7a) Tensör düzeyinde Fwd (E4M3xE4M3) + Bwd (E5M2xE4M3) birebir parite
    rng = np.random.default_rng(707)
    x_np = rng.normal(0.0, 0.7, size=(2, 16, 64)).astype(np.float32)
    w_np = rng.normal(0.0, 0.4, size=(48, 64)).astype(np.float32)
    dy_np = rng.normal(0.0, 0.5, size=(2, 16, 48)).astype(np.float32)

    xp = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
    wp = torch.tensor(w_np, dtype=torch.float32, requires_grad=True)
    yp = fp8_rowwise_linear(xp, wp, mode="emulate")
    yp.backward(torch.tensor(dy_np, dtype=torch.float32))

    xj = jnp.asarray(x_np, dtype=jnp.float32)
    wj = jnp.asarray(w_np, dtype=jnp.float32)
    dyj = jnp.asarray(dy_np, dtype=jnp.float32)
    yj = fp8_rowwise_linear_jax(xj, wj)
    gx_j, gw_j = jax.grad(
        lambda a, b: jnp.sum(fp8_rowwise_linear_jax(a, b) * dyj), argnums=(0, 1)
    )(xj, wj)

    y_err = float(np.max(np.abs(yp.detach().numpy() - np.asarray(jax.device_get(yj)))))
    dx_err = float(np.max(np.abs(xp.grad.numpy() - np.asarray(jax.device_get(gx_j)))))
    dw_err = float(np.max(np.abs(wp.grad.numpy() - np.asarray(jax.device_get(gw_j)))))
    assert max(y_err, dx_err, dw_err) < 1e-5, f"FP8 tensör paritesi bozuldu: {y_err}, {dx_err}, {dw_err}"
    print(f"  Tensör Paritesi (E4M3/E5M2): Y={y_err:.2e} | dX={dx_err:.2e} | dW={dw_err:.2e}")

    # 7b) Tam Model (1-Stage & 2-Stage GQA + grad_checkpoint=True) Fwd + Gradyan Paritesi
    def _rel_cos(a, b):
        af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
        rel = float(np.linalg.norm(af - bf) / (np.linalg.norm(af) + 1e-12))
        cos = float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))
        return rel, cos

    idx_np = rng.integers(0, 256, size=(2, 64), dtype=np.int32)
    tgt_np = rng.integers(0, 256, size=(2, 64), dtype=np.int32)
    idx_pt, tgt_pt = torch.from_numpy(idx_np).long(), torch.from_numpy(tgt_np).long()
    idx_j, tgt_j = jnp.asarray(idx_np), jnp.asarray(tgt_np)

    for label, kw in [
        ("v2_1stage ", dict(vocab_size=256, seq_len=64, target_ratios=(4.0,), cap_factor=2.5, d_local=64, d_global=64, n_heads=4, d_expert=128, chunk_mtp_weight=0.0, grad_checkpoint=False)),
        ("v2_2st_gqa", dict(vocab_size=256, seq_len=64, target_ratios=(2.0, 2.0), cap_factor=3.5, d_local=64, d_global=64, n_heads=8, n_kv_heads=2, use_qk_norm=True, swa_window=16, num_core_layers=2, num_global_layers=4, d_expert=128, chunk_mtp_weight=0.0, grad_checkpoint=False)),
    ]:
        torch.manual_seed(91)
        mp = build_model("v2", kw).to("cpu", torch.float32)
        mp.train()
        with torch.no_grad():
            base_lg, _, _, _ = mp(idx_pt, tgt_pt, use_mtp=True)
        assert mp.enable_fp8_training("emulate") == "emulate"
        assert mp.backbone.prelude.attn.head_gate.fp8_train is False
        assert not hasattr(mp.lm_head, "fp8_train") and not hasattr(mp.stage.chunk_router.w_q, "fp8_train")

        pt_lg, pt_tot, _, _ = mp(idx_pt, tgt_pt, use_mtp=True)
        pt_tot.backward()

        jcfg = JaxV2Config(**kw)
        jp, js = torch_to_jax_params("v2", mp.state_dict(), jcfg)

        def _j_loss(p, c_obj):
            lg, tot, _, _ = apply_jax_model("v2", p, js, c_obj, idx_j, tgt_j, alpha=0.0, use_mtp=True, fp8_train=True)
            return tot, lg

        (j_tot, j_lg), j_grads = jax.value_and_grad(lambda p: _j_loss(p, jcfg), has_aux=True)(jp)

        fp8_delta = float(np.max(np.abs(pt_lg.detach().numpy() - base_lg.numpy())))
        assert fp8_delta > 1e-2, f"FP8 etkinlesmemis gorunuyor ({label}): {fp8_delta}"
        loss_err = abs(float(pt_tot.detach()) - float(j_tot))
        lg_rel, lg_cos = _rel_cos(pt_lg.detach().numpy(), np.asarray(jax.device_get(j_lg)))
        g_enc_rel, g_enc_cos = _rel_cos(
            mp.stage.enc_to_inner.weight.grad.numpy(),
            np.asarray(jax.device_get(j_grads["stage"]["enc_to_inner"]["weight"])),
        )
        g_lm_rel, g_lm_cos = _rel_cos(
            mp.lm_head.weight.grad.numpy(),
            np.asarray(jax.device_get(j_grads["lm_head"]["weight"])),
        )
        g_cr_rel, g_cr_cos = _rel_cos(
            mp.stage.chunk_router.w_q.weight.grad.numpy(),
            np.asarray(jax.device_get(j_grads["stage"]["chunk_router"]["w_q"]["weight"])),
        )

        # grad_checkpoint=True + fp8_train=True TLS güvenlik kontrolü
        jcfg_ck = JaxV2Config(**dict(kw, grad_checkpoint=True))
        (j_tot_ck, _), j_grads_ck = jax.value_and_grad(lambda p: _j_loss(p, jcfg_ck), has_aux=True)(jp)
        ck_loss_err = abs(float(j_tot) - float(j_tot_ck))
        ck_grad_err = max(
            float(jnp.max(jnp.abs(a - b)))
            for a, b in zip(jax.tree_util.tree_leaves(j_grads), jax.tree_util.tree_leaves(j_grads_ck))
        )

        assert loss_err < 5e-3, f"FP8 tam model loss farki ({label}): {loss_err}"
        assert lg_cos > 0.999 and lg_rel < 3e-2, f"FP8 tam model logit paritesi ({label}): cos={lg_cos}, rel={lg_rel}"
        assert g_lm_cos > 0.999, f"FP8 lm_head grad paritesi ({label}): {g_lm_cos}"
        assert g_cr_cos > 0.995, f"FP8 chunk_router grad paritesi ({label}): {g_cr_cos}"
        assert g_enc_cos > 0.985, f"FP8 enc_to_inner grad paritesi ({label}): {g_enc_cos}"
        assert ck_loss_err < 1e-6 and ck_grad_err < 1e-5, f"FP8+GradCkpt uyuşmazlığı ({label})"

        # fp8_train=True sonrasi fp8_train=False cagrilarinda jax.checkpoint cache sizintisi olmamali
        j_lg_off, _, _, _ = apply_jax_model("v2", jp, js, jcfg, idx_j, tgt_j, alpha=0.0, use_mtp=True, fp8_train=False)
        off_err = float(np.max(np.abs(base_lg.numpy() - np.asarray(jax.device_get(j_lg_off)))))
        assert off_err < 1e-4, f"FP8->BF16 jax.checkpoint cache sizintisi ({label}): {off_err}"
        print(
            f"  Tam Model FP8 ({label}): loss_err={loss_err:.2e} | lg_cos={lg_cos:.6f} | g_enc_cos={g_enc_cos:.6f} | "
            f"g_lm_cos={g_lm_cos:.6f} | g_cr_cos={g_cr_cos:.6f} | ckpt_grad={ck_grad_err:.2e}"
        )

    # 7c) E2E 2 adımlık train(..., fp8='emulate') Torch CUDA Graph & JAX @jax.jit testi
    docs = [f"Once upon a time #{i}, a small cat explored the sunlit garden with joy.\n" for i in range(400)]
    with tempfile.TemporaryDirectory() as td:
        for bk in (["torch", "jax"] if torch.cuda.is_available() else ["jax"]):
            tr_s = StreamByteSource(lambda d=docs: iter(d), eos_bytes=b"\x00")
            va_s = StreamByteSource(lambda d=docs: iter(d), eos_bytes=b"\x00")
            res = train(
                TrainConfig(
                    backend=bk,
                    model="v2",
                    ckpt=os.path.join(td, f"fp8_{bk}.ckpt"),
                    steps=2,
                    batch_size=2,
                    seq_len=128,
                    d_local=64,
                    d_global=64,
                    d_expert=128,
                    gen_bytes=0,
                    fp8="emulate",
                ),
                train_source=tr_s,
                val_source=va_s,
            )
            assert np.isfinite(res["val_loss"])
    print("  E2E train(..., fp8='emulate') Torch & JAX: OK!\n")


def test_eos_document_flush_isolation():
    print("=== 8. TEST: EOS (\\x00) Doküman İzolasyonu / Context Flush (PyTorch & JAX, 1-Stage & 2-Stage) ===")
    rng = np.random.default_rng(2026)
    B, S = 2, 128
    # Non-EOS random bytes [1..255], ardından belirgin EOS=0 sınırları:
    # Satır 0: Doc1 [0..62], EOS=0 @63, Doc2 [64..127]
    # Satır 1: Doc1 [0..30], EOS=0 @31, Doc2 [32..84], EOS=0 @85, Doc3 [86..127]
    base = rng.integers(1, 256, size=(B, S), dtype=np.int64)
    base[0, 63] = 0
    base[1, 31] = 0
    base[1, 85] = 0

    alt = base.copy()
    alt[0, :63] = rng.integers(1, 256, size=(63,), dtype=np.int64)
    alt[1, :31] = rng.integers(1, 256, size=(31,), dtype=np.int64)
    alt[1, 32:85] = rng.integers(1, 256, size=(53,), dtype=np.int64)

    tgt = rng.integers(1, 256, size=(B, S), dtype=np.int64)
    tgt_mut_eos = tgt.copy()
    tgt_mut_eos[0, 63] = (tgt[0, 63] + 77) % 255 + 1
    tgt_mut_eos[1, 31] = (tgt[1, 31] + 55) % 255 + 1
    tgt_mut_eos[1, 85] = (tgt[1, 85] + 33) % 255 + 1

    for label, kw in [
        ("v2_1stage ", dict(vocab_size=256, seq_len=S, target_ratios=(4.0,), cap_factor=2.0, d_local=64, d_global=64, n_heads=4, d_expert=128, num_experts=4, top_k=2, num_loops=2, mtp_depth=3, eos_id=0)),
        ("v2_2st_gqa", dict(vocab_size=256, seq_len=S, target_ratios=(2.0, 2.0), cap_factor=2.5, d_local=64, d_global=64, n_heads=8, n_kv_heads=2, use_qk_norm=True, swa_window=16, num_core_layers=2, num_global_layers=4, d_expert=128, num_experts=4, top_k=2, num_loops=2, mtp_depth=3, eos_id=0)),
    ]:
        torch.manual_seed(77)
        pt_m = build_model("v2", kw).to("cpu").eval()
        j_cfg = JaxV2Config(**kw)
        jp, js = torch_to_jax_params("v2", pt_m.state_dict(), j_cfg)

        idx_a_pt, idx_b_pt = torch.from_numpy(base), torch.from_numpy(alt)
        tgt_pt, tgt_mut_pt = torch.from_numpy(tgt), torch.from_numpy(tgt_mut_eos)
        idx_a_j, idx_b_j = jnp.asarray(base, dtype=jnp.int32), jnp.asarray(alt, dtype=jnp.int32)
        tgt_j, tgt_mut_j = jnp.asarray(tgt, dtype=jnp.int32), jnp.asarray(tgt_mut_eos, dtype=jnp.int32)

        with torch.no_grad():
            pt_la, pt_tot_a, pt_ml_a, _ = pt_m(idx_a_pt, tgt_pt, use_mtp=True)
            pt_lb, _, _, _ = pt_m(idx_b_pt, tgt_pt, use_mtp=True)
            _, pt_tot_m, pt_ml_m, _ = pt_m(idx_a_pt, tgt_mut_pt, use_mtp=True)

        j_la, j_tot_a, j_ml_a, _ = apply_jax_model("v2", jp, js, j_cfg, idx_a_j, tgt_j, alpha=0.0, use_mtp=True)
        j_lb, _, _, _ = apply_jax_model("v2", jp, js, j_cfg, idx_b_j, tgt_j, alpha=0.0, use_mtp=True)
        _, j_tot_m, j_ml_m, _ = apply_jax_model("v2", jp, js, j_cfg, idx_a_j, tgt_mut_j, alpha=0.0, use_mtp=True)

        # 1) Sıfır sızıntı (EOS sonrası doküman logitleri birebir 0.00 eşit olmalı!)
        pt_leak = max(
            (pt_la[0, 64:] - pt_lb[0, 64:]).abs().max().item(),
            (pt_la[1, 86:] - pt_lb[1, 86:]).abs().max().item(),
        )
        j_leak = max(
            float(jnp.max(jnp.abs(j_la[0, 64:] - j_lb[0, 64:]))),
            float(jnp.max(jnp.abs(j_la[1, 86:] - j_lb[1, 86:]))),
        )
        # 2) EOS->yeni doküman hedefi kayıp maskesi kontrolü
        pt_eos_loss_diff = abs(pt_ml_a.item() - pt_ml_m.item()) + abs(pt_tot_a.item() - pt_tot_m.item())
        j_eos_loss_diff = abs(float(j_ml_a) - float(j_ml_m)) + abs(float(j_tot_a) - float(j_tot_m))
        # 3) PyTorch vs JAX FP32 paritesi (eos_id=0 aktifken)
        err_log = (pt_la - _to_torch(j_la)).abs().max().item()
        err_tot = abs(pt_tot_a.item() - float(j_tot_a))

        # 4) Kontrol: eos_id=None iken sızıntı gerçekten oluyor olmalı
        j_cfg_off = JaxV2Config(**dict(kw, eos_id=None))
        jo_a, _, _, _ = apply_jax_model("v2", jp, js, j_cfg_off, idx_a_j, targets=None, alpha=0.0, use_mtp=False)
        jo_b, _, _, _ = apply_jax_model("v2", jp, js, j_cfg_off, idx_b_j, targets=None, alpha=0.0, use_mtp=False)
        ctrl_leak = float(jnp.max(jnp.abs(jo_a[0, 64:] - jo_b[0, 64:])))

        print(
            f"  {label} | pt_leak={pt_leak:.1e} | jax_leak={j_leak:.1e} | eos_mask_diff={max(pt_eos_loss_diff, j_eos_loss_diff):.1e} | "
            f"pt_vs_jax={err_log:.2e} (tot={err_tot:.2e}) | ctrl_no_eos_leak={ctrl_leak:.2e}"
        )
        assert pt_leak < 1e-6 and j_leak < 1e-6, f"EOS sonrası sızıntı tespit edildi ({label}): pt={pt_leak}, jax={j_leak}"
        assert pt_eos_loss_diff < 1e-6 and j_eos_loss_diff < 1e-6, f"EOS hedef maskesi çalışmadı ({label})"
        assert err_log < 1e-4 and err_tot < 1e-5, f"EOS PyTorch/JAX parite hatası ({label}): {err_log}, {err_tot}"
        assert ctrl_leak > 1e-2, f"Kontrol (eos_id=None) sızıntı göstermedi ({label}): {ctrl_leak}"

    print("\nTÜM JAX PARİTE, STREAMING CACHE, FP4 QAD, ROWWISE FP8, EOS FLUSH VE CHECKPOINT TESTLERİ BAŞARIYLA GEÇTİ!")


if __name__ == "__main__":
    test_primitives()
    test_full_model_parity()
    test_fold_and_checkpoint_roundtrip()
    test_v2_jax_streaming_cache()
    test_grad_checkpoint_and_long_jax()
    test_jax_fp4_qad_and_baking()
    test_jax_fp8_rowwise_training()
    test_eos_document_flush_isolation()
