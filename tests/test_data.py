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

    # StreamByteSource: çok-byte'lı EOS damgalama (b"\n\n\x00\n\n" ve "<|endoftext|>")
    docs = ["AAA", "BBB"]
    ss = StreamByteSource(lambda: iter(docs), eos_bytes=b"\n\n\x00\n\n")
    raw_b = bytes(ss.next_batch(1, 15)[0].tolist())
    assert raw_b == b"AAA\n\n\x00\n\nBBB\n\n\x00\n\n", f"Beklenmeyen EOS damgası: {raw_b!r}"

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


if __name__ == "__main__":
    test_sources()
    test_feeders()
    test_decoupled_train()
    print("\nTÜM VERİ KAYNAĞI & BESLEYİCİ TESTLERİ BAŞARIYLA GEÇTİ!")
