"""
TAI-SLM Birleşik Pretraining CLI (PyTorch/Triton & Saf JAX/XLA).
Kullanım:
  python3 scripts/train_pretrain.py --backend auto|torch|jax --model v1|v2 ...
"""

import os
import sys
import argparse

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tai_slm.trainer import TrainConfig, train


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser(description="TAI-SLM v1.1 / v2 Birleşik Pretraining (PyTorch/Triton & JAX/XLA)")
    p.add_argument("--backend", choices=["auto", "torch", "jax"], default="auto")
    p.add_argument("--model", choices=["v1", "v2"], default="v2")
    p.add_argument("--data", type=str, default=os.path.join(REPO_ROOT, "data", "tinystories_full_eos.bin"))
    p.add_argument("--ckpt", type=str, default=None)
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
    p.add_argument("--d-expert", type=int, default=512)
    p.add_argument("--num-experts", type=int, default=8)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--num-loops", type=int, default=2)
    a = p.parse_args()
    return TrainConfig(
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
        d_expert=a.d_expert,
        num_experts=a.num_experts,
        top_k=a.top_k,
        num_loops=a.num_loops,
    )


if __name__ == "__main__":
    train(parse_args())
