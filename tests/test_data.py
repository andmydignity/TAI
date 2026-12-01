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
    TorchBatchFeeder,
    JaxBatchFeeder,
)
from tai_slm.trainer import TrainConfig, train


def test_sources():
    print("=== 1. TEST: ByteSource (Memmap, Stream, TextFile) ===")
    arr = np.arange(1024, dtype=np.uint8)
    ms = MemmapByteSource(arr, seed=7)
    out = np.empty((4, 33), dtype=np.uint8)
    ret = ms.next_batch(4, 32, out=out)
    assert ret is out and out.shape == (4, 33) and out.dtype == np.uint8

    # StreamByteSource: callable factory -> otomatik başa sarma + EOS=0 kontrolü
    docs = ["Merhaba dünya!", b"Hello TAI-SLM v2!"]
    ss = StreamByteSource(lambda: iter(docs), eos_byte=0)
    b1 = ss.next_batch(2, 16)
    b2 = ss.next_batch(2, 16)
    assert b1.shape == (2, 17) and b2.shape == (2, 17)
    assert 0 in b1.tolist()[0] or 0 in b1.tolist()[1]

    # Tek kullanımlık iterator -> tükendiğinde StopIteration
    oneshot = StreamByteSource(iter(["abc"]), eos_byte=0)
    try:
        oneshot.next_batch(1, 32)
        raise AssertionError("StopIteration bekleniyordu")
    except StopIteration:
        pass

    # TextFileByteSource: çoklu dosya akışı
    with tempfile.TemporaryDirectory() as td:
        p1 = os.path.join(td, "a.txt")
        p2 = os.path.join(td, "b.txt")
        with open(p1, "wb") as f:
            f.write(b"First file content. " * 20)
        with open(p2, "wb") as f:
            f.write(b"Second file content. " * 20)
        tfs = TextFileByteSource([p1, p2], eos_byte=0)
        tb = tfs.next_batch(3, 64)
        assert tb.shape == (3, 65) and tb.dtype == np.uint8
    print("  ByteSource testleri: OK!")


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
