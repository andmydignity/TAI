"""
TAI-SLM Veri Kaynağı (ByteSource) & Besleyici (BatchFeeder) Ayrıştırma Testleri.
"""

import os
import sys
import tempfile
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tai_slm.data import (
    MemmapByteSource,
    StreamByteSource,
    TextFileByteSource,
    HuggingFaceByteSource,
    TorchBatchFeeder,
    JaxBatchFeeder,
)
from tai_slm.trainer import TrainConfig, train


def test_sources():
    print("=== 1. TEST: ByteSource (Memmap, Stream, TextFile, HuggingFace + EOS Damgalama) ===")
    arr = np.arange(1024, dtype=np.uint8)
    ms = MemmapByteSource(arr, seed=7)
    out = np.empty((4, 33), dtype=np.uint8)
    ret = ms.next_batch(4, 32, out=out)
    assert ret is out and out.shape == (4, 33) and out.dtype == np.uint8
    st_ms = ms.state_dict()
    b_ms_next = ms.next_batch(4, 32)
    ms_res = MemmapByteSource(arr, seed=999)
    ms_res.load_state_dict(st_ms)
    assert np.array_equal(b_ms_next, ms_res.next_batch(4, 32))

    # StreamByteSource: çok-byte'lı EOS damgalama (b"\n\n\x00\n\n" ve "<|endoftext|>")
    docs = ["AAA", "BBB"]
    ss = StreamByteSource(lambda: iter(docs), eos_bytes=b"\n\n\x00\n\n")
    raw_b = bytes(ss.next_batch(1, 15)[0].tolist())
    assert raw_b == b"AAA\n\n\x00\n\nBBB\n\n\x00\n\n", f"Beklenmeyen EOS damgası: {raw_b!r}"

    ss_cursor = StreamByteSource(lambda: iter(["Doc0_", "Doc1_", "Doc2_", "Doc3_"]), eos_bytes=b"|")
    _ = ss_cursor.next_batch(1, 5)  # Doc0_| tüketilir
    st_ss = ss_cursor.state_dict()
    next_ss = ss_cursor.next_batch(1, 6)
    ss_res = StreamByteSource(lambda: iter(["Doc0_", "Doc1_", "Doc2_", "Doc3_"]), eos_bytes=b"|")
    ss_res.load_state_dict(st_ss)
    assert np.array_equal(next_ss, ss_res.next_batch(1, 6))

    ss_tok = StreamByteSource(lambda: iter(["Hi", "Bye"]), eos_bytes="<|endoftext|>")
    raw_tok = bytes(ss_tok.next_batch(1, 30)[0].tolist())
    assert raw_tok == b"Hi<|endoftext|>Bye<|endoftext|>"

    # Tek kullanımlık iterator -> tükendiğinde StopIteration
    oneshot = StreamByteSource(iter(["abc"]), eos_bytes=b"\x00")
    try:
        oneshot.next_batch(1, 32)
        raise AssertionError("StopIteration bekleniyordu")
    except StopIteration:
        pass

    # TextFileByteSource: chunk_bytes=4 iken bile EOS sadece dosya sonuna basılmalı!
    with tempfile.TemporaryDirectory() as td:
        p1 = os.path.join(td, "a.txt")
        p2 = os.path.join(td, "b.txt")
        with open(p1, "wb") as f:
            f.write(b"12345678")
        with open(p2, "wb") as f:
            f.write(b"ABCDEFGH")
        tfs = TextFileByteSource([p1, p2], eos_bytes=b"\x00", chunk_bytes=4)
        tb = bytes(tfs.next_batch(1, 17)[0].tolist())
        assert tb == b"12345678\x00ABCDEFGH\x00", f"Dosya ortasına EOS sızdı: {tb!r}"

    # HuggingFaceByteSource (mock datasets.load_dataset -> offline doğrulama)
    import types
    fake_ds_mod = types.ModuleType("datasets")
    call_log = []

    class _FakeIterableDS:
        def __init__(self, rows):
            self._rows = list(rows)
        def shuffle(self, seed=42, buffer_size=10):
            call_log.append(("shuffle", seed, buffer_size))
            return self
        def skip(self, n):
            call_log.append(("skip", n))
            return _FakeIterableDS(self._rows[n:])
        def __iter__(self):
            return iter(self._rows)

    def _fake_load(path, name=None, split="train", streaming=True, **kw):
        call_log.append(("load", path, name, split, streaming))
        return _FakeIterableDS([{"text": "Story1"}, {"text": "Story2"}])

    fake_ds_mod.load_dataset = _fake_load
    old_mod = sys.modules.get("datasets")
    sys.modules["datasets"] = fake_ds_mod
    try:
        hf_src = HuggingFaceByteSource(
            "roneneldan/TinyStories",
            split="train",
            text_field="text",
            eos_bytes=b"\x00",
            shuffle_buffer=100,
            seed=7,
        )
        hb = bytes(hf_src.next_batch(1, 27)[0].tolist())
        assert hb == b"Story1\x00Story2\x00Story1\x00Story2\x00", f"HF stream çıktısı hatalı: {hb!r}"
        assert ("load", "roneneldan/TinyStories", None, "train", True) in call_log
        assert ("shuffle", 7, 100) in call_log and ("shuffle", 8, 100) in call_log

        hf_r1 = HuggingFaceByteSource(
            "roneneldan/TinyStories",
            split="train",
            text_field="text",
            eos_bytes=b"\x00",
            shuffle_buffer=100,
            seed=7,
        )
        b_part1 = bytes(hf_r1.next_batch(1, 6)[0].tolist())  # seq_len+1 = 7B -> Story1\x00
        assert b_part1 == b"Story1\x00", f"Story1\\x00 bekliyordu: {b_part1!r}"
        st_hf = hf_r1.state_dict()
        hf_r2 = HuggingFaceByteSource(
            "roneneldan/TinyStories",
            split="train",
            text_field="text",
            eos_bytes=b"\x00",
            shuffle_buffer=100,
            seed=7,
        )
        hf_r2.load_state_dict(st_hf)
        b_part2 = bytes(hf_r2.next_batch(1, 6)[0].tolist())
        assert b_part2 == b"Story2\x00", f"HF resume Story2\\x00 bekliyordu: {b_part2!r}"
        assert ("skip", 1) in call_log
    finally:
        if old_mod is None:
            sys.modules.pop("datasets", None)
        else:
            sys.modules["datasets"] = old_mod

    print("  ByteSource + EOS Damgalama + HuggingFaceByteSource testleri: OK!")


def test_feeders():
    print("=== 2. TEST: TorchBatchFeeder & JaxBatchFeeder ===")
    import torch
    import jax

    docs = ["Once upon a time, there was a brave little byte. " * 10]
    src_t = StreamByteSource(lambda: iter(docs), eos_byte=0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf = TorchBatchFeeder(src_t, batch_size=3, seq_len=64, device=dev)
    try:
        xb, yb = tf.next()
        assert xb.shape == (3, 64) and yb.shape == (3, 64)
        assert xb.device.type == dev.type
        assert torch.equal(xb[:, 1:], yb[:, :-1])
    finally:
        tf.close()

    src_j1 = StreamByteSource(lambda: iter(docs), eos_byte=0)
    jf1 = JaxBatchFeeder(src_j1, batch_size=3, seq_len=64, grad_accum=1)
    try:
        xj, yj = jf1.next()
        assert xj.shape == (3, 64) and yj.shape == (3, 64)
        assert bool(np.array_equal(np.asarray(jax.device_get(xj))[:, 1:], np.asarray(jax.device_get(yj))[:, :-1]))
    finally:
        jf1.close()

    src_j2 = StreamByteSource(lambda: iter(docs), eos_byte=0)
    jf2 = JaxBatchFeeder(src_j2, batch_size=2, seq_len=64, grad_accum=3)
    try:
        xj, yj = jf2.next()
        assert xj.shape == (3, 2, 64) and yj.shape == (3, 2, 64)
        assert bool(np.array_equal(np.asarray(jax.device_get(xj))[:, :, 1:], np.asarray(jax.device_get(yj))[:, :, :-1]))
    finally:
        jf2.close()
    print("  TorchBatchFeeder & JaxBatchFeeder testleri: OK!")


def test_decoupled_train():
    print("=== 3. TEST: StreamByteSource -> train() (Torch & JAX) ===")
    corpus = [
        "Once upon a time, there was a little girl named Lily who loved books. " * 8,
        "In a sunny valley, a small fox discovered a sparkling blue stream. " * 8,
    ]
    with tempfile.TemporaryDirectory() as td:
        for backend, ext in [("torch", "pt"), ("jax", "npz")]:
            tr_src = StreamByteSource(lambda: iter(corpus), eos_byte=0)
            va_src = StreamByteSource(lambda: iter(corpus), eos_byte=0)
            cfg = TrainConfig(
                backend=backend,
                model="v2",
                steps=2,
                batch_size=2,
                seq_len=128,
                eval_iters=1,
                gen_bytes=0,
                cuda_graph=False,
                d_local=64,
                d_global=64,
                n_heads=2,
                d_expert=128,
                num_experts=4,
                ckpt=os.path.join(td, f"stream_{backend}.{ext}"),
            )
            res = train(cfg, train_source=tr_src, val_source=va_src)
            assert os.path.isfile(res["ckpt"])
            assert np.isfinite(res["val_loss"])
    print("  Decoupled Stream -> train() (Torch & JAX): OK!")


def test_checkpoint_resume_and_moe_logging():
    print("=== 4. TEST: Colab Tam Durum Checkpoint / Resume (Optimizer Momentum) & Canlı MoE Dağılım Loglama ===")
    import json
    import torch
    import jax
    import jax.numpy as jnp
    from tai_slm import build_model, TAISLMv2Config, BF16SRMuonHybrid, split_muon_adam_params
    from tai_slm.jax_slm import JaxV2Config, init_jax_model, init_muon_hybrid_state, muon_hybrid_step
    from tai_slm.ckpt_convert import save_jax_checkpoint, load_jax_checkpoint

    # 4a) PyTorch BF16SRMuonHybrid state_dict / load_state_dict (BF16 buf/m + FP32 v koruması!)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(11)
    m_a = build_model("v2", TAISLMv2Config(seq_len=64, d_local=64, d_global=64, n_heads=2, d_expert=128, num_experts=4)).to(dev, torch.bfloat16)
    mp_a, ap_a = split_muon_adam_params(m_a)
    opt_a = BF16SRMuonHybrid(mp_a, ap_a, lr=8e-3, adam_lr=2.5e-3, use_sr=True)
    xb = torch.randint(0, 256, (2, 64), device=dev)
    yb = torch.randint(0, 256, (2, 64), device=dev)
    for _ in range(2):
        opt_a.zero_grad(set_to_none=False)
        _, loss_a, _, _ = m_a(xb, yb, use_mtp=True, return_logits=False)
        loss_a.backward()
        opt_a.step()
    opt_sd = opt_a.state_dict()
    assert opt_sd["step_count"] == 2

    m_b = build_model("v2", TAISLMv2Config(seq_len=64, d_local=64, d_global=64, n_heads=2, d_expert=128, num_experts=4)).to(dev, torch.bfloat16)
    m_b.load_state_dict(m_a.state_dict(), strict=True)
    mp_b, ap_b = split_muon_adam_params(m_b)
    opt_b = BF16SRMuonHybrid(mp_b, ap_b, lr=8e-3, adam_lr=2.5e-3, use_sr=True)
    opt_b.load_state_dict(opt_sd)
    assert opt_b._step_count == 2
    for pa, pb in zip(mp_a, mp_b):
        assert torch.equal(opt_a.state[pa]["buf"], opt_b.state[pb]["buf"])
        assert opt_b.state[pb]["buf"].dtype == torch.bfloat16
    for pa, pb in zip(ap_a, ap_b):
        if pa.grad is None:
            continue
        assert torch.equal(opt_a.adam_opt.state[pa]["m"], opt_b.adam_opt.state[pb]["m"])
        assert opt_b.adam_opt.state[pb]["v"].dtype == torch.float32
        assert torch.equal(opt_a.adam_opt.state[pa]["v"], opt_b.adam_opt.state[pb]["v"])
    # Devam eden adım hatasız ve sonlu çalışmalı
    opt_b.zero_grad(set_to_none=False)
    _, loss_b, _, _ = m_b(xb, yb, use_mtp=True, return_logits=False)
    loss_b.backward()
    opt_b.step()
    assert int(opt_b._step_t.item()) == 3
    print("  PyTorch BF16SRMuonHybrid (buf BF16 + AdamW m BF16 / v FP32 + step_t): OK!")

    # 4b) JAX save_jax_checkpoint / load_jax_checkpoint opt_state bit-birebir koruması
    (jp, js), jcfg = init_jax_model("v2", JaxV2Config(seq_len=64, d_local=64, d_global=64, n_heads=2, d_expert=128, num_experts=4), jax.random.PRNGKey(5), dtype=jnp.bfloat16)
    jo = init_muon_hybrid_state(jp)
    dummy_g = jax.tree_util.tree_map(lambda a: jnp.ones_like(a) * 0.01, jp)
    jp, jo = muon_hybrid_step(jp, dummy_g, jo, jnp.asarray(1.0), jax.random.PRNGKey(6))
    with tempfile.TemporaryDirectory() as td_j:
        p_npz = os.path.join(td_j, "opt_roundtrip.npz")
        save_jax_checkpoint(p_npz, "v2", jcfg, jp, js, folded=True, opt_state=jo, train_state={"step": 1})
        ld_j = load_jax_checkpoint(p_npz)
        assert int(ld_j["opt_state"]["step"]) == 1
        max_o_diff = max(
            float(jnp.max(jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32))))
            for a, b in zip(jax.tree_util.tree_leaves(jo["pstate"]), jax.tree_util.tree_leaves(ld_j["opt_state"]["pstate"]))
        )
        assert max_o_diff == 0.0, f"JAX opt_state roundtrip diff: {max_o_diff}"
    print("  JAX .npz opt_state (Muon buf + AdamW m/v) Bit-Birebir Round-Trip: OK!")

    # 4c) Uçtan Uca Periyodik Kayıt, Rotasyon, Resume='auto', Çoklu Çekirdek MoE & metrics.jsonl (Torch + JAX)
    raw_bytes = np.frombuffer(
        ("Once upon a time, a curious cat counted tiny stars under moonlight. " * 200).encode("utf-8"),
        dtype=np.uint8,
    )
    with tempfile.TemporaryDirectory() as td:
        for backend, ext in [("torch", "pt"), ("jax", "npz")]:
            save_d = os.path.join(td, f"run_{backend}")
            common_kw = dict(
                backend=backend,
                model="v2",
                batch_size=2,
                seq_len=128,
                eval_iters=1,
                gen_bytes=0,
                cuda_graph=True,
                d_local=64,
                d_global=64,
                n_heads=4,
                d_expert=128,
                num_experts=4,
                num_core_layers=2,
                num_global_layers=2,
                save_dir=save_d,
                save_every=2,
                keep_last=2,
                log_every=2,
                resume="auto",
            )
            # Faz 1: 0 -> 4 adım
            tr1, va1 = MemmapByteSource(raw_bytes, seed=42), MemmapByteSource(raw_bytes, seed=43)
            res1 = train(TrainConfig(steps=4, **common_kw), train_source=tr1, val_source=va1)
            assert np.isfinite(res1["val_loss"])
            assert os.path.isfile(os.path.join(save_d, f"step_0000002.{ext}"))
            assert os.path.isfile(os.path.join(save_d, f"latest.{ext}"))
            assert os.path.isfile(os.path.join(save_d, f"final.{ext}"))
            metrics_path = os.path.join(save_d, "metrics.jsonl")
            assert os.path.isfile(metrics_path)

            if backend == "torch":
                ck1 = torch.load(os.path.join(save_d, "latest.pt"), map_location="cpu", weights_only=False)
                assert ck1["step"] == 4 and ck1["optimizer"]["step_count"] == 4
                adam_states = list(ck1["optimizer"]["adam"]["optimizer"]["state"].values())
                assert any(st["v"].dtype == torch.float32 and st["v"].abs().max().item() > 0.0 for st in adam_states if "v" in st)
            else:
                ck1 = load_jax_checkpoint(os.path.join(save_d, "latest.npz"))
                assert ck1["train_state"]["step"] == 4 and int(ck1["opt_state"]["step"]) == 4

            # Faz 2: 4 -> 10 adım (resume="auto" + checkpoint rotasyonu + Torch CUDA Graph yeniden yakalama)
            tr2, va2 = MemmapByteSource(raw_bytes, seed=999), MemmapByteSource(raw_bytes, seed=43)
            res2 = train(TrainConfig(steps=10, **common_kw), train_source=tr2, val_source=va2)
            assert np.isfinite(res2["val_loss"])
            step_files = sorted(f for f in os.listdir(save_d) if f.startswith("step_") and f.endswith(f".{ext}"))
            assert step_files == [f"step_0000006.{ext}", f"step_0000008.{ext}"], f"Rotasyon hatası: {step_files}"

            with open(metrics_path, "r", encoding="utf-8") as mf:
                recs = [json.loads(line) for line in mf if line.strip()]
            steps_logged = [r["step"] for r in recs]
            assert 10 in steps_logged and len(recs) >= 5
            for r in recs:
                assert len(r["moe"]) == 2
                for c_stat in r["moe"]:
                    assert 95.0 <= sum(c_stat["pct"]) <= 105.0
                    assert 0.0 <= c_stat["entropy"] <= 1.0
                    assert c_stat["dead"] >= 0

            # Faz 3: Aynı steps=10 ile tekrar -> zaten tamamlanmış uyarısı + metrics/step bozulmamalı
            n_recs_before = len(recs)
            tr3, va3 = MemmapByteSource(raw_bytes, seed=42), MemmapByteSource(raw_bytes, seed=43)
            _ = train(TrainConfig(steps=10, **common_kw), train_source=tr3, val_source=va3)
            with open(metrics_path, "r", encoding="utf-8") as mf:
                n_recs_after = sum(1 for line in mf if line.strip())
            assert n_recs_after == n_recs_before
            print(f"  E2E Checkpoint/Resume + Rotasyon + Çoklu-Çekirdek MoE Log ({backend}): OK!")


if __name__ == "__main__":
    test_sources()
    test_feeders()
    test_decoupled_train()
    test_checkpoint_resume_and_moe_logging()
    print("\nTÜM VERİ KAYNAĞI, CHECKPOINT/RESUME VE MOE LOGLAMA TESTLERİ BAŞARIYLA GEÇTİ!")
