"""
TAI-SLM v2 Olay-Güdümlü Akışkan Önbellek (Event-Driven Streaming KV/Conv/EMA Cache) Doğrulama & Hız Testi:
1. FP32 Birebir Matematiksel Parite (< 1e-4): 1-Stage & 2-Stage (katlanmamış [3L] ve katlanmış [F]), SWA halka sarımı (M > 32).
2. Sınırsız Uzunluk Büyüme Testi: seq_len=64 modelde >64 chunk (prefill 32 + 350 decode_step).
3. Eğitilmiş 4KB Checkpoint BF16 Parite + GPU (RTX 3050) & CPU (FP32) Hız Kıyaslaması (`use_cache=False` vs `True`).
"""

import os
import sys
import time
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tai_slm import build_model, TAISLMv2Config, load_memmap_bytes


def _cache_nbytes(obj) -> int:
    seen = set()
    total = 0

    def _walk(x):
        nonlocal total
        if isinstance(x, torch.Tensor):
            if id(x) not in seen:
                seen.add(id(x))
                total += x.numel() * x.element_size()
        elif isinstance(x, dict):
            for v in x.values():
                _walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                _walk(v)

    _walk(obj)
    return total


def _make_sample_bytes(length: int) -> list:
    data_path = os.path.join(REPO_ROOT, "data", "tinystories_full_eos.bin")
    if os.path.exists(data_path):
        _, val_mm = load_memmap_bytes(data_path, val_fraction=0.01)
        if len(val_mm) > length + 1024:
            return val_mm[1024 : 1024 + length].astype("int64").tolist()
    base = b"Once upon a time, there was a little girl named Lily who loved to write clean Python code. "
    rep = (base * ((length // len(base)) + 1))[:length]
    return list(rep)


def _count_global_kv_bytes(inner_cache) -> int:
    """Global omurgadaki tüm KV cache ('k', 'v') tensörlerinin toplam bayt boyutunu ölç."""
    total = 0
    if isinstance(inner_cache, dict):
        for k, v in inner_cache.items():
            if k in ("k", "v") and isinstance(v, torch.Tensor):
                total += v.numel() * v.element_size()
            else:
                total += _count_global_kv_bytes(v)
    elif isinstance(inner_cache, (list, tuple)):
        for item in inner_cache:
            total += _count_global_kv_bytes(item)
    return total


def test_fp32_parity():
    print("=== 1. TEST: FP32 Birebir Akışkan Parite (CPU IEEE < 1e-4 & CUDA TF32 < 2e-3, M > 32 SWA Sarımı) ===")
    seq_len = 256
    prefill_len = 64
    idx_np = _make_sample_bytes(seq_len)

    configs = [
        ("v2_1stage", dict(seq_len=seq_len, target_ratios=(4.0,), cap_factor=2.5, d_local=64, d_global=64, n_heads=4, d_expert=128, num_experts=8, top_k=2, num_loops=2, chunk_mtp_weight=0.0)),
        ("v2_2stage", dict(seq_len=seq_len, target_ratios=(2.0, 2.0), cap_factor=3.5, d_local=64, d_global=64, n_heads=4, d_expert=128, num_experts=8, top_k=2, num_loops=2, chunk_mtp_weight=0.0)),
        ("v2_1st_gqa", dict(seq_len=seq_len, target_ratios=(4.0,), cap_factor=2.5, d_local=64, d_global=64, n_heads=8, n_kv_heads=2, use_qk_norm=True, rope_theta=500000.0, swa_window=16, num_core_layers=2, num_global_layers=4, d_expert=128, num_experts=8, top_k=2, num_loops=2, chunk_mtp_weight=0.0)),
        ("v2_2st_gqa", dict(seq_len=seq_len, target_ratios=(2.0, 2.0), cap_factor=3.5, d_local=64, d_global=64, n_heads=8, n_kv_heads=2, use_qk_norm=True, rope_theta=500000.0, swa_window=16, num_core_layers=2, num_global_layers=4, d_expert=128, num_experts=8, top_k=2, num_loops=2, chunk_mtp_weight=0.0)),
    ]

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    modes = [
        ("2L-PreNorm", {}, False),
        ("3L-PN", {"use_post_norm": True, "use_foldable_ffn": True}, False),
        ("F-PN", {"use_post_norm": True, "use_foldable_ffn": True}, True),
    ]
    for label, kw in configs:
        for fold_tag, extra_kw, folded in modes:
            cfg_kw = dict(kw, **extra_kw)
            for dev in devices:
                torch.manual_seed(42)
                idx = torch.tensor([idx_np], dtype=torch.long, device=dev)
                m = build_model("v2", TAISLMv2Config(**cfg_kw)).to(device=dev, dtype=torch.float32)
                m.set_fold_anneal(0.0 if (folded or not m.config.use_foldable_ffn) else 0.7)
                if folded:
                    m.fold_all()
                m.eval()

                with torch.no_grad():
                    par_logits, _, _, _ = m(idx, targets=None, use_mtp=False)

                    pre_logits, cache = m.prefill_stream(idx[:, :prefill_len])
                    step_outs = [pre_logits]
                    for t in range(prefill_len, seq_len):
                        step_outs.append(m.decode_step(idx[:, t : t + 1], cache))
                    stream_logits = torch.cat(step_outs, dim=1)

                max_err = (par_logits - stream_logits).abs().max().item()
                tot_b = cache["total_steps"]
                bnd_b = cache["boundary_steps"]
                skip_pct = (1.0 - bnd_b / tot_b) * 100.0
                inner_c = cache["inner"]
                while isinstance(inner_c, dict) and "inner" in inner_c:
                    inner_c = inner_c["inner"]
                chunks_executed = inner_c["prelude"]["pos"]

                tol = 1e-4 if dev.type == "cpu" else 2e-3
                print(
                    f"  {label:10s} [{fold_tag}|{dev.type.upper():4s}] | max_err={max_err:.2e} | "
                    f"global_chunks={chunks_executed} (SWA>32={'EVET' if chunks_executed > 32 else 'HAYIR'}) | skip={skip_pct:.1f}%"
                )
                assert chunks_executed > 32, f"SWA halka tamponu test edilemedi: global_chunks={chunks_executed} <= 32"
                assert max_err < tol, f"{dev.type} parite hatası ({max_err}) >= {tol}"

    # 4:1 GQA Global KV Cache bellek tasarrufu kontrolü
    mha_cfg = TAISLMv2Config(seq_len=256, target_ratios=(4.0,), cap_factor=2.5, d_local=64, d_global=64, n_heads=8, n_kv_heads=8, swa_window=16, num_core_layers=2, num_global_layers=4, d_expert=128, chunk_mtp_weight=0.0)
    gqa_cfg = TAISLMv2Config(seq_len=256, target_ratios=(4.0,), cap_factor=2.5, d_local=64, d_global=64, n_heads=8, n_kv_heads=2, swa_window=16, num_core_layers=2, num_global_layers=4, d_expert=128, chunk_mtp_weight=0.0)
    m_mha = build_model("v2", mha_cfg).eval()
    m_gqa = build_model("v2", gqa_cfg).eval()
    with torch.no_grad():
        c_mha = m_mha.prefill_stream(torch.tensor([idx_np[:64]], dtype=torch.long))[1]
        c_gqa = m_gqa.prefill_stream(torch.tensor([idx_np[:64]], dtype=torch.long))[1]
    kv_b_mha = _count_global_kv_bytes(c_mha["inner"])
    kv_b_gqa = _count_global_kv_bytes(c_gqa["inner"])
    kv_ratio = kv_b_mha / max(1, kv_b_gqa)
    print(f"  GQA Global KV Cache Tasarrufu (8:2): MHA={kv_b_mha/1024:.1f} KB vs GQA={kv_b_gqa/1024:.1f} KB ({kv_ratio:.2f}x daha küçük)")
    assert abs(kv_ratio - 4.0) < 1e-6, f"Beklenen 4.0x KV küçülmesi elde edilemedi: {kv_ratio}"
    print()


def test_unbounded_cache_growth():
    print("=== 2. TEST: Sınırsız Uzunluk Büyümesi (seq_len=64, 382 Byte > m_cap=64) ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(11)
    cfg = TAISLMv2Config(
        seq_len=64, target_ratios=(4.0,), cap_factor=1.5, d_local=64, d_global=64,
        n_heads=4, d_expert=128, num_experts=8, top_k=2, num_loops=2, chunk_mtp_weight=0.0,
    )
    m = build_model("v2", cfg).to(device=device, dtype=torch.bfloat16)
    m.fold_all()
    m.eval()

    prompt = torch.tensor([_make_sample_bytes(32)], dtype=torch.long, device=device)
    out, stats = m.generate_stream(prompt, max_new_bytes=350, temperature=0.8, top_k=25, return_stats=True)
    assert out.shape == (1, 382), f"Beklenmeyen şekil: {out.shape}"
    out_zero = m.generate_stream(prompt, max_new_bytes=0)
    assert out_zero.shape == (1, 32)
    print(
        f"  OK: 32 + 350 = {out.size(1)}B | chunks={stats['boundary_bytes']}/{stats['total_bytes']} | "
        f"ort_chunk={stats['avg_chunk_len']:.2f}B | skip={stats['skip_rate']*100:.1f}%\n"
    )


def test_ckpt_parity_and_benchmarks():
    ckpt_path = os.path.join(REPO_ROOT, "tai_slm_v2_bf16_folded_4096b_cmtp.pt")
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint bulunamadı, atlaniyor: {ckpt_path}")
        return

    print("=== 3. TEST: Eğitilmiş 4KB Checkpoint BF16 Parite + GPU & CPU Hız Kıyaslaması ===")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = dict(ckpt["config"])
    if "use_second_conv" not in cfg_dict and any(".core.conv2." in k for k in ckpt["model"]):
        cfg_dict["use_second_conv"] = True
    if "use_cross_pass_gate" not in cfg_dict and any(".core.cross_pass_gate." in k for k in ckpt["model"]):
        cfg_dict["use_cross_pass_gate"] = True
    if "use_post_norm" not in cfg_dict and any(".post_norm1." in k for k in ckpt["model"]):
        cfg_dict["use_post_norm"] = True
    if "use_foldable_ffn" not in cfg_dict and any(".ffn.w2." in k for k in ckpt["model"]):
        cfg_dict["use_foldable_ffn"] = True
    cfg = TAISLMv2Config(**cfg_dict)

    # 3a) GPU BF16 Parite (prefill 512 + 256 step vs parallel 768)
    gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_gpu = build_model("v2", cfg)
    m_gpu.fold_all()
    m_gpu.load_state_dict(ckpt["model"], strict=True)
    m_gpu = m_gpu.to(device=gpu, dtype=torch.bfloat16).eval()

    seq_check = torch.tensor([_make_sample_bytes(768)], dtype=torch.long, device=gpu)
    with torch.no_grad():
        par_log, _, _, _ = m_gpu(seq_check, targets=None, use_mtp=False)
        pre_log, cache = m_gpu.prefill_stream(seq_check[:, :512])
        steps = [pre_log]
        for t in range(512, 768):
            steps.append(m_gpu.decode_step(seq_check[:, t : t + 1], cache))
        str_log = torch.cat(steps, dim=1)

    diff_all = (par_log.float() - str_log.float()).abs()
    greedy_match = (par_log.argmax(dim=-1) == str_log.argmax(dim=-1)).float().mean().item() * 100.0
    cache_mb = _cache_nbytes(cache) / (1024 ** 2)
    skip_pct = (1.0 - cache["boundary_steps"] / cache["total_steps"]) * 100.0
    avg_chunk = cache["total_steps"] / cache["boundary_steps"]
    print(
        f"  BF16 768B Parite ({gpu.type.upper()}): max_err={diff_all.max().item():.4f} | mean_err={diff_all.mean().item():.4f} | "
        f"argmax_eslesme={greedy_match:.2f}% | ort_chunk={avg_chunk:.2f}B | Global skip={skip_pct:.1f}% | "
        f"Cache={cache_mb:.2f} MB (M_cap={m_gpu.stage.m_cap})"
    )
    assert greedy_match > 98.0, f"BF16 argmax eşleşmesi beklenenden düşük: {greedy_match:.2f}%"

    # 3b) GPU Hız Kıyaslaması: 37B+512B ve 2048B+512B (use_cache=False vs Eager Stream vs CUDA Graph Stream + FP4 Cache)
    if gpu.type == "cuda":
        # Greedy CUDA Graph == Eager Birebir Eşleşme Testi (BF16 ve FP4!)
        for fp4_flag, tag in [(False, "BF16"), (True, "FP4-Baked")]:
            m_gpu.enable_fp4_qad(fp4_flag)
            p_chk = torch.tensor([_make_sample_bytes(512)], dtype=torch.long, device=gpu)
            _ = m_gpu.generate_stream(p_chk, max_new_bytes=32, temperature=1e-4, top_k=1, cuda_graph=True)
            # Logit eşitliklerinde (BF16/FP4 tie) multinomial rastgeleliği graph hatası sanılmasın: aynı tohum!
            torch.manual_seed(1234)
            out_eag, st_e = m_gpu.generate_stream(p_chk, max_new_bytes=64, temperature=1e-4, top_k=1, return_stats=True, cuda_graph=False)
            torch.manual_seed(1234)
            out_cg, st_cg = m_gpu.generate_stream(p_chk, max_new_bytes=64, temperature=1e-4, top_k=1, return_stats=True, cuda_graph=True)
            assert torch.equal(out_eag, out_cg), f"{tag} CUDA Graph vs Eager greedy eşleşmedi!"
            assert st_e["decode_boundary_bytes"] == st_cg["decode_boundary_bytes"]
            print(f"  Streaming CUDA Graph Greedy Parite [{tag}]: 64/64 Byte Birebir Eşit! (bnd={st_cg['decode_boundary_bytes']})")

        m_gpu.enable_fp4_qad(False)
        for p_len, gen_len in [(37, 512), (2048, 512)]:
            prompt = torch.tensor([_make_sample_bytes(p_len)], dtype=torch.long, device=gpu)
            # Warmup
            torch.manual_seed(0)
            _ = m_gpu.generate(prompt, max_new_bytes=8, use_cache=False)
            _ = m_gpu.generate_stream(prompt, max_new_bytes=32, cuda_graph=True)
            torch.cuda.synchronize()

            torch.manual_seed(42)
            t0 = time.perf_counter()
            out_nocache = m_gpu.generate(prompt, max_new_bytes=gen_len, use_cache=False)
            torch.cuda.synchronize()
            dt_nocache = time.perf_counter() - t0

            torch.manual_seed(42)
            t0 = time.perf_counter()
            out_cache, st = m_gpu.generate_stream(prompt, max_new_bytes=gen_len, return_stats=True, cuda_graph=True)
            torch.cuda.synchronize()
            dt_cache = time.perf_counter() - t0

            assert out_nocache.size(1) == p_len + gen_len and out_cache.size(1) == p_len + gen_len
            bps_nc = gen_len / dt_nocache
            bps_c = gen_len / dt_cache
            print(
                f"  GPU Hız ({p_len:4d}B + {gen_len}B): "
                f"Recompute={dt_nocache:6.2f}s ({bps_nc:6.1f} B/s) | "
                f"CUDAGraphStream={dt_cache:5.2f}s ({bps_c:6.1f} B/s) | "
                f"Hızlanma={dt_nocache/dt_cache:5.1f}x | DecodeSkip={st['decode_skip_rate']*100:.1f}%"
            )

        # 3b-ii) FP4 Baked eval() Streaming Hızı
        m_gpu.enable_fp4_qad(True)
        prompt_fp4 = torch.tensor([_make_sample_bytes(2048)], dtype=torch.long, device=gpu)
        _ = m_gpu.generate_stream(prompt_fp4, max_new_bytes=32, cuda_graph=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _, st_f4 = m_gpu.generate_stream(prompt_fp4, max_new_bytes=512, return_stats=True, cuda_graph=True)
        torch.cuda.synchronize()
        dt_f4 = time.perf_counter() - t0
        print(f"  GPU FP4-Baked Stream (2048B + 512B): {dt_f4:5.2f}s ({512.0/dt_f4:6.1f} B/s) | DecodeSkip={st_f4['decode_skip_rate']*100:.1f}%")
        m_gpu.enable_fp4_qad(False)

    # 3c) CPU Hız Kıyaslaması (CPU'da yerel FPU hızı için float32 ile adil bellek-bant-genişliği kıyası)
    m_cpu = build_model("v2", cfg)
    m_cpu.fold_all()
    m_cpu.load_state_dict(ckpt["model"], strict=True)
    m_cpu = m_cpu.to(device=torch.device("cpu"), dtype=torch.float32).eval()

    p_cpu_len, gen_cpu_len = 512, 128
    prompt_cpu = torch.tensor([_make_sample_bytes(p_cpu_len)], dtype=torch.long)
    _ = m_cpu.generate(prompt_cpu, max_new_bytes=2, use_cache=False)
    _ = m_cpu.generate(prompt_cpu, max_new_bytes=2, use_cache=True)

    t0 = time.perf_counter()
    _ = m_cpu.generate(prompt_cpu, max_new_bytes=gen_cpu_len, use_cache=False)
    dt_cpu_nc = time.perf_counter() - t0

    t0 = time.perf_counter()
    _, st_cpu = m_cpu.generate_stream(prompt_cpu, max_new_bytes=gen_cpu_len, return_stats=True)
    dt_cpu_c = time.perf_counter() - t0

    print(
        f"  CPU Hız (FP32, {p_cpu_len}B + {gen_cpu_len}B): "
        f"Recompute={dt_cpu_nc:6.2f}s ({gen_cpu_len/dt_cpu_nc:6.1f} B/s) | "
        f"StreamCache={dt_cpu_c:5.2f}s ({gen_cpu_len/dt_cpu_c:6.1f} B/s) | "
        f"Hızlanma={dt_cpu_nc/dt_cpu_c:5.1f}x | DecodeSkip={st_cpu['decode_skip_rate']*100:.1f}%"
    )
    print()


def test_2stage_cuda_graph_parity_and_bench():
    print("=== 4. TEST: 2-Stage N-Stage CUDA Graph Streaming Parite & Hız (GQA + QK-Norm + 2xCore/4xGlobal) ===")
    if not torch.cuda.is_available():
        print("  CUDA yok; 2-Stage CUDA Graph testi atlandı.\n")
        return

    gpu = torch.device("cuda")
    torch.manual_seed(7)
    cfg = TAISLMv2Config(
        seq_len=512,
        target_ratios=(2.0, 2.0),
        cap_factor=3.0,
        d_local=128,
        d_global=192,
        n_heads=8,
        n_kv_heads=2,
        use_qk_norm=True,
        rope_theta=500000.0,
        swa_window=32,
        num_core_layers=2,
        num_global_layers=4,
        d_expert=256,
        num_experts=8,
        top_k=2,
        num_loops=2,
        chunk_mtp_weight=0.0,
        use_post_norm=True,
        use_foldable_ffn=True,
    )
    m2 = build_model("v2", cfg).to(device=gpu, dtype=torch.bfloat16)
    m2.fold_all()
    m2.eval()

    p_chk = torch.tensor([_make_sample_bytes(256)], dtype=torch.long, device=gpu)
    for fp4_flag, tag in [(False, "BF16"), (True, "FP4-Baked")]:
        m2.enable_fp4_qad(fp4_flag)
        _ = m2.generate_stream(p_chk, max_new_bytes=16, temperature=1e-4, top_k=1, cuda_graph=True)
        torch.manual_seed(1234)
        out_eag, st_e = m2.generate_stream(p_chk, max_new_bytes=64, temperature=1e-4, top_k=1, return_stats=True, cuda_graph=False)
        torch.manual_seed(1234)
        out_cg, st_cg = m2.generate_stream(p_chk, max_new_bytes=64, temperature=1e-4, top_k=1, return_stats=True, cuda_graph=True)
        assert torch.equal(out_eag, out_cg), f"2-Stage {tag} CUDA Graph vs Eager greedy eşleşmedi!"
        assert st_e["decode_boundary_bytes"] == st_cg["decode_boundary_bytes"]
        assert st_e["stage_decode_boundaries"] == st_cg["stage_decode_boundaries"]
        assert len(st_cg["stage_decode_boundaries"]) == 2
        print(
            f"  2-Stage CUDA Graph Greedy Parite [{tag}]: 64/64 Byte Birebir Eşit! "
            f"(stage_bnds={st_cg['stage_decode_boundaries']})"
        )

    m2.enable_fp4_qad(False)
    p_len, gen_len = 512, 512
    prompt = torch.tensor([_make_sample_bytes(p_len)], dtype=torch.long, device=gpu)
    _ = m2.generate(prompt, max_new_bytes=8, use_cache=False)
    _ = m2.generate_stream(prompt, max_new_bytes=16, cuda_graph=False)
    _ = m2.generate_stream(prompt, max_new_bytes=16, cuda_graph=True)
    torch.cuda.synchronize()

    torch.manual_seed(42)
    t0 = time.perf_counter()
    _ = m2.generate(prompt, max_new_bytes=gen_len, use_cache=False)
    torch.cuda.synchronize()
    dt_nc = time.perf_counter() - t0

    torch.manual_seed(42)
    t0 = time.perf_counter()
    _, st_eag = m2.generate_stream(prompt, max_new_bytes=gen_len, return_stats=True, cuda_graph=False)
    torch.cuda.synchronize()
    dt_eag = time.perf_counter() - t0

    torch.manual_seed(42)
    t0 = time.perf_counter()
    _, st_cg = m2.generate_stream(prompt, max_new_bytes=gen_len, return_stats=True, cuda_graph=True)
    torch.cuda.synchronize()
    dt_cg = time.perf_counter() - t0

    m2.enable_fp4_qad(True)
    _ = m2.generate_stream(prompt, max_new_bytes=16, cuda_graph=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _, st_f4 = m2.generate_stream(prompt, max_new_bytes=gen_len, return_stats=True, cuda_graph=True)
    torch.cuda.synchronize()
    dt_f4 = time.perf_counter() - t0
    m2.enable_fp4_qad(False)

    print(
        f"  2-Stage GPU Hız ({p_len}B + {gen_len}B): Recompute={gen_len/dt_nc:6.1f} B/s | "
        f"EagerStream={gen_len/dt_eag:6.1f} B/s | CUDAGraph={gen_len/dt_cg:6.1f} B/s ({dt_eag/dt_cg:.2f}x CG/Eager, "
        f"{dt_nc/dt_cg:.1f}x Recompute) | FP4-CG={gen_len/dt_f4:6.1f} B/s | stage_bnds={st_cg['stage_decode_boundaries']}"
    )

    # Ardışık Çoklu Çağrıda Kalıcı CUDA Graph Önbellek Yeniden Kullanımı & Sızıntısızlık Testi
    p_a = torch.tensor([_make_sample_bytes(256)], dtype=torch.long, device=gpu)
    p_b = torch.tensor([[((b * 13 + 7) % 256) for b in range(384)]], dtype=torch.long, device=gpu)
    out_a_e = m2.generate_stream(p_a, max_new_bytes=64, temperature=1e-4, top_k=1, cuda_graph=False)
    out_a_g1 = m2.generate_stream(p_a, max_new_bytes=64, temperature=0.7, top_k=1, cuda_graph=True)
    out_b_g1 = m2.generate_stream(p_b, max_new_bytes=64, temperature=0.9, top_k=1, cuda_graph=True)
    m2._clear_stream_cg_cache()
    out_a_fresh = m2.generate_stream(p_a, max_new_bytes=64, temperature=0.7, top_k=1, cuda_graph=True)
    m2._clear_stream_cg_cache()
    out_b_fresh = m2.generate_stream(p_b, max_new_bytes=64, temperature=0.9, top_k=1, cuda_graph=True)
    assert torch.equal(out_a_e, out_a_g1), "Eager vs cached CG paritesi bozuldu!"
    assert torch.equal(out_a_g1, out_a_fresh) and torch.equal(out_b_g1, out_b_fresh), "Kalıcı CG cache hit vs fresh capture paritesi bozuldu!"
    out_stoch = m2.generate_stream(p_a, max_new_bytes=48, temperature=0.8, top_k=25, cuda_graph=True)
    assert len(set(out_stoch[0, -48:].tolist())) > 3, "In-graph multinomial RNG dondu!"
    assert len(m2._stream_cg_cache) <= 2
    print(f"  Kalıcı CG Önbellek Çoklu Çağrı Paritesi & In-Graph RNG: OK! (cache_entries={len(m2._stream_cg_cache)})")
    print("\nTÜM V2 STREAMING CACHE DOĞRULAMA VE HIZ TESTLERİ BAŞARIYLA GEÇTİ!")


if __name__ == "__main__":
    test_fp32_parity()
    test_unbounded_cache_growth()
    test_ckpt_parity_and_benchmarks()
    test_2stage_cuda_graph_parity_and_bench()
