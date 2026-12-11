"""
TAI-SLM Birleşik Pretraining CLI (PyTorch/Triton & Saf JAX/XLA).
Kullanım:
  python3 scripts/train_pretrain.py --backend auto|torch|jax --model v1|v2 ...
"""

import os
import sys
import codecs
import argparse

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tai_slm.data import HuggingFaceByteSource
from tai_slm.trainer import TrainConfig, train


def _parse_eos_arg(val: str):
    if val is None or val == "" or val.lower() == "none":
        return None
    return codecs.decode(val, "unicode_escape").encode("utf-8", errors="surrogateescape").decode("utf-8", errors="replace").encode("utf-8") if "\\x" not in val else codecs.decode(val, "unicode_escape").encode("latin1")


def parse_args():
    p = argparse.ArgumentParser(description="TAI-SLM v1.1 / v2 Birleşik Pretraining (PyTorch/Triton & JAX/XLA)")
    p.add_argument("--backend", choices=["auto", "torch", "jax"], default="auto")
    p.add_argument("--model", choices=["v1", "v2"], default="v2")
    p.add_argument("--data", type=str, default=os.path.join(REPO_ROOT, "data", "tinystories_full_eos.bin"))
    p.add_argument("--ckpt", type=str, default=None)
    # HuggingFace Streaming Veri Kaynağı (opsiyonel; verilirse --data yerine kullanılır)
    p.add_argument("--hf-dataset", type=str, default=None, help="Ör. roneneldan/TinyStories veya HuggingFaceFW/fineweb-edu")
    p.add_argument("--hf-config", type=str, default=None, help="HF alt-küme / config adı (opsiyonel)")
    p.add_argument("--hf-train-split", type=str, default="train")
    p.add_argument("--hf-val-split", type=str, default=None, help="Boş bırakılırsa train akışı val için de kullanılır")
    p.add_argument("--hf-field", type=str, default="text", help="Metin sütunu adı")
    p.add_argument("--hf-shuffle-buffer", type=int, default=0, help="HF streaming karıştırma tamponu (0=kapalı)")
    p.add_argument("--eos-bytes", type=str, default="\\x00", help="Her doküman sonuna damgalanan EOS (ör. '\\x00', '\\n\\n\\x00\\n\\n', '<|endoftext|>', 'none')")
    # Eğitim
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--fold-warmup", type=int, default=25)
    p.add_argument("--eval-iters", type=int, default=20)
    p.add_argument("--gen-bytes", type=int, default=360)
    p.add_argument("--no-cuda-graph", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    # Mimari
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--target-ratios", type=str, default="4.0")
    p.add_argument("--ratio-loss-weight", type=float, default=0.03)
    p.add_argument("--chunk-mtp-weight", type=float, default=0.20)
    p.add_argument("--chunk-mtp-horizons", type=int, default=2)
    p.add_argument("--chunk-mtp-bytes", type=int, default=4)
    p.add_argument("--mtp-depth", type=int, default=3)
    p.add_argument("--post-norm", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--fold", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--d-local", type=int, default=192)
    p.add_argument("--d-global", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-kv-heads", type=int, default=None, help="GQA KV kafa sayısı (None=MHA)")
    p.add_argument("--d-expert", type=int, default=512)
    p.add_argument("--num-experts", type=int, default=8)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--num-loops", type=int, default=2)
    p.add_argument("--qk-norm", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--rope-theta", type=float, default=10000.0)
    p.add_argument("--swa-window", type=int, default=32)
    p.add_argument("--num-core-layers", type=int, default=1)
    p.add_argument("--num-global-layers", type=int, default=2)
    p.add_argument("--moe-bias-lr", type=float, default=5e-3)
    p.add_argument("--moe-bias-cooldown", type=float, default=0.10)
    p.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--eos-id", type=int, default=0,
                   help="EOS byte ID'sinde doküman izolasyonu / context flush (0=\\x00 varsayılan, -1=kapalı)")
    p.add_argument("--fp8", choices=["auto", "on", "off", "emulate"], default="auto",
                   help="Donanım-algılamalı Rowwise FP8 eğitim (auto: SM>=8.9 & TPU v6e+'da aktif; TPU v5e ve RTX 3050'de BF16)")
    p.add_argument("--jax-devices", type=int, default=0,
                   help="JAX çoklu-cihaz Data Parallel (shard_map) cihaz sayısı (0=otomatik uyumlu cihazlar, 1=tek cihaz)")
    p.add_argument("--jax-sharding", choices=["auto", "dp", "fsdp"], default="auto",
                   help="JAX çoklu-cihaz paralellik modu (auto: >=100M param FSDP/ZeRO-3, küçük DP; dp: kopyalanmış; fsdp: blok-bazlı ZeRO-3 + sharded Muon)")
    # Colab / Drive Checkpoint & Loglama
    p.add_argument("--save-dir", type=str, default=None, help="Ara/son checkpoint ve metrics.jsonl klasörü (ör. Google Drive yolu)")
    p.add_argument("--save-every", type=int, default=0, help="Her N adımda optimizer+momentum dahil tam checkpoint al (0=kapalı)")
    p.add_argument("--keep-last", type=int, default=3, help="Diskte saklanacak en son step_*.pt/.npz sayısı (<=0: hepsini tut)")
    p.add_argument("--resume", type=str, default=None, help="Eğitime devam edilecek checkpoint yolu veya 'auto' (<save-dir>/latest.*)")
    p.add_argument("--log-every", type=int, default=0, help="Değerlendirme, MoE yük dağılımı ve JSONL log aralığı (0=steps//6)")
    a = p.parse_args()
    cfg = TrainConfig(
        backend=a.backend,
        model=a.model,
        data=a.data,
        ckpt=a.ckpt,
        steps=a.steps,
        batch_size=a.batch_size,
        grad_accum=a.grad_accum,
        seq_len=a.seq_len,
        fold_warmup=a.fold_warmup,
        eval_iters=a.eval_iters,
        gen_bytes=a.gen_bytes,
        cuda_graph=(not a.no_cuda_graph),
        seed=a.seed,
        patch_size=a.patch_size,
        target_ratios=a.target_ratios,
        ratio_loss_weight=a.ratio_loss_weight,
        chunk_mtp_weight=a.chunk_mtp_weight,
        chunk_mtp_horizons=a.chunk_mtp_horizons,
        chunk_mtp_bytes=a.chunk_mtp_bytes,
        mtp_depth=a.mtp_depth,
        post_norm=a.post_norm,
        fold=a.fold,
        d_local=a.d_local,
        d_global=a.d_global,
        n_heads=a.n_heads,
        n_kv_heads=a.n_kv_heads,
        d_expert=a.d_expert,
        num_experts=a.num_experts,
        top_k=a.top_k,
        num_loops=a.num_loops,
        use_qk_norm=a.qk_norm,
        rope_theta=a.rope_theta,
        swa_window=a.swa_window,
        num_core_layers=a.num_core_layers,
        num_global_layers=a.num_global_layers,
        moe_bias_lr=a.moe_bias_lr,
        moe_bias_cooldown_frac=a.moe_bias_cooldown,
        grad_checkpoint=a.grad_checkpoint,
        eos_id=(None if a.eos_id < 0 else a.eos_id),
        fp8=a.fp8,
        jax_devices=a.jax_devices,
        jax_sharding=a.jax_sharding,
        save_dir=a.save_dir,
        save_every=a.save_every,
        keep_last=a.keep_last,
        resume=a.resume,
        log_every=a.log_every,
    )
    train_src, val_src = None, None
    if a.hf_dataset:
        eos = _parse_eos_arg(a.eos_bytes)
        train_src = HuggingFaceByteSource(
            path=a.hf_dataset,
            name=a.hf_config,
            split=a.hf_train_split,
            text_field=a.hf_field,
            eos_bytes=eos,
            shuffle_buffer=a.hf_shuffle_buffer,
            seed=a.seed,
        )
        if a.hf_val_split:
            val_src = HuggingFaceByteSource(
                path=a.hf_dataset,
                name=a.hf_config,
                split=a.hf_val_split,
                text_field=a.hf_field,
                eos_bytes=eos,
                shuffle_buffer=0,
                seed=a.seed + 1,
            )
    return cfg, train_src, val_src


if __name__ == "__main__":
    cfg, tr_src, va_src = parse_args()
    train(cfg, train_source=tr_src, val_source=va_src)
