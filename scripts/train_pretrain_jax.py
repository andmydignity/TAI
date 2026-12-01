"""
TAI-SLM v1.1 & v2 Saf JAX / XLA (TPU v6e / GPU / CPU) Pretraining Scripti.
- Sıfır PyTorch / Triton / Flax / Optax bağımlılığı.
- Tek-Fazlı v2 (Plain 2L + Pre-Norm) veya 2-Fazlı katlamalı @jax.jit.
"""

import os
import sys
import time
import math
import queue
import threading
import argparse
import numpy as np
import jax
import jax.numpy as jnp

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tai_slm.jax_slm import (
    JaxV1Config,
    JaxV2Config,
    compute_m_cap,
    init_jax_model,
    apply_jax_model,
    update_moe_biases_jax,
    init_muon_hybrid_state,
    muon_hybrid_step,
    fold_params_and_opt,
    is_muon_param,
    count_params_jax,
    generate_jax,
)
from tai_slm.ckpt_convert import save_jax_checkpoint


def load_memmap_bytes_np(path: str, val_fraction: float = 0.01):
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    split = int(len(mm) * (1.0 - val_fraction))
    return mm[:split], mm[split:]


def get_batch_np(data_mm: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator):
    max_ix = len(data_mm) - seq_len - 1
    ix = rng.integers(0, max_ix, size=batch_size, dtype=np.int64)
    offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]
    buf = data_mm[ix[:, None] + offsets].astype(np.int32)
    return buf[:, :-1], buf[:, 1:]


class AsyncNumpyPrefetcher:
    """CPU thread'i ile np.memmap'ten arka planda batch hazırlayıp jax.device_put ile besler."""
    def __init__(self, data_mm: np.ndarray, batch_size: int, seq_len: int, grad_accum: int = 1, seed: int = 42, prefetch_count: int = 3):
        self.data_mm = data_mm
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.grad_accum = max(1, int(grad_accum))
        self.rng = np.random.default_rng(seed)
        self.q = queue.Queue(maxsize=prefetch_count)
        self._stop = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        while not self._stop:
            x_np, y_np = get_batch_np(self.data_mm, self.batch_size * self.grad_accum, self.seq_len, self.rng)
            if self.grad_accum > 1:
                x_np = x_np.reshape(self.grad_accum, self.batch_size, self.seq_len)
                y_np = y_np.reshape(self.grad_accum, self.batch_size, self.seq_len)
            item = (jax.device_put(x_np), jax.device_put(y_np))
            while not self._stop:
                try:
                    self.q.put(item, timeout=0.05)
                    break
                except queue.Full:
                    continue

    def next(self):
        return self.q.get()

    def close(self):
        self._stop = True
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=1.0)


def _walk_count_muon_adam(params):
    n_muon, n_adam = 0, 0

    def _rec(node, prefix=""):
        nonlocal n_muon, n_adam
        if isinstance(node, dict):
            for k, v in node.items():
                _rec(v, f"{prefix}.{k}" if prefix else str(k))
        else:
            if is_muon_param(prefix, node):
                n_muon += int(node.size)
            else:
                n_adam += int(node.size)

    _rec(params)
    return n_muon, n_adam


def _model_bytes_mb(params) -> float:
    return sum(int(x.size) * np.dtype(x.dtype).itemsize for x in jax.tree_util.tree_leaves(params)) / (1024 ** 2)


def parse_args():
    p = argparse.ArgumentParser(description="TAI-SLM v1.1 / v2 JAX Pretraining (TPU v6e / GPU / CPU)")
    p.add_argument("--model", choices=["v1", "v2"], default="v2")
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--target-ratios", type=str, default="4.0")
    p.add_argument("--ratio-loss-weight", type=float, default=0.03)
    p.add_argument("--chunk-mtp-weight", type=float, default=0.20)
    p.add_argument("--chunk-mtp-horizons", type=int, default=2)
    p.add_argument("--chunk-mtp-bytes", type=int, default=4)
    p.add_argument("--mtp-depth", type=int, default=3)
    p.add_argument("--post-norm", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--fold", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--d-local", type=int, default=192)
    p.add_argument("--d-global", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-expert", type=int, default=512)
    p.add_argument("--num-experts", type=int, default=8)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--num-loops", type=int, default=2)
    p.add_argument("--fold-warmup", type=int, default=25)
    p.add_argument("--eval-iters", type=int, default=20)
    p.add_argument("--data", type=str, default=os.path.join(REPO_ROOT, "data", "tinystories_full_eos.bin"))
    p.add_argument("--ckpt", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    is_v2 = args.model == "v2"
    train_mm, val_mm = load_memmap_bytes_np(args.data, val_fraction=0.01)
    val_rng = np.random.default_rng(123)

    max_steps = args.steps
    batch_size = args.batch_size
    grad_accum = max(1, int(args.grad_accum))
    seq_len = args.seq_len
    max_lr = 2.5e-3
    min_lr = 2e-4

    if is_v2:
        cfg_in = JaxV2Config(
            vocab_size=256,
            seq_len=seq_len,
            target_ratios=args.target_ratios,
            ratio_loss_weight=args.ratio_loss_weight,
            d_local=args.d_local,
            d_global=args.d_global,
            n_heads=args.n_heads,
            d_expert=args.d_expert,
            num_experts=args.num_experts,
            top_k=args.top_k,
            num_loops=args.num_loops,
            mtp_depth=args.mtp_depth,
            chunk_mtp_weight=args.chunk_mtp_weight,
            chunk_mtp_horizons=args.chunk_mtp_horizons,
            chunk_mtp_bytes=args.chunk_mtp_bytes,
            use_post_norm=args.post_norm,
            use_foldable_ffn=args.fold,
        )
    else:
        cfg_in = JaxV1Config(
            vocab_size=256,
            seq_len=seq_len,
            patch_size=args.patch_size,
            d_local=args.d_local,
            d_global=args.d_global,
            n_heads=args.n_heads,
            d_expert=args.d_expert,
            num_experts=args.num_experts,
            top_k=args.top_k,
            num_loops=args.num_loops,
            mtp_depth=3,
        )

    key = jax.random.PRNGKey(42)
    key, init_key = jax.random.split(key)
    (params, state), cfg = init_jax_model(args.model, cfg_in, init_key, dtype=jnp.bfloat16)
    opt_state = init_muon_hybrid_state(params)

    params_before = count_params_jax(params)
    mb_before = _model_bytes_mb(params)
    n_muon, n_adam = _walk_count_muon_adam(params)

    devs = jax.devices()
    print(f"JAX Cihazı   : {devs[0]} ({devs[0].platform.upper()}, adet={len(devs)})")
    print(f"Veri Seti    : {os.path.basename(args.data)} ({len(train_mm)/1e9:.2f} GB train / {len(val_mm)/1e6:.1f} MB val, memmap)")
    if is_v2:
        caps = []
        cl = seq_len
        for r in cfg.target_ratios:
            cl = compute_m_cap(cl, r, cap_factor=cfg.cap_factor, align=64)
            caps.append(cl)
        cmtp_hdr = (
            f", ChunkMTP(w={cfg.chunk_mtp_weight:g}, H={cfg.chunk_mtp_horizons}, K={cfg.chunk_mtp_bytes})"
            if cfg.chunk_mtp_weight > 0.0
            else ""
        )
        conv_tag = "2x" if cfg.use_second_conv else "1x"
        norm_tag = "SandwichNorm" if cfg.use_post_norm else "PreNorm"
        ffn_tag = "3->2 Fold" if cfg.use_foldable_ffn else "2L-FFN"
        mtp_tag = "Byte-MTP" if cfg.mtp_depth > 1 else "NoByteMTP"
        print(f"Model        : TAI-SLM v2 JAX (H-Net ratios={cfg.target_ratios}, M_cap={caps}, seq={seq_len}, T={cfg.num_loops} Loop, {conv_tag}ShortConv+SWA, {cfg.num_experts}E Top-{cfg.top_k}, {mtp_tag}{cmtp_hdr}, {norm_tag}, {ffn_tag})")
    else:
        print(f"Model        : TAI-SLM v1.1 JAX ({cfg.patch_size}B BLT, seq={seq_len}, T={cfg.num_loops} Loop, {cfg.num_experts}E Top-{cfg.top_k})")
    print(f"Eğitim Param : {params_before/1e6:.2f}M (Muon: {n_muon/1e6:.2f}M @ 4B/p | AdamW: {n_adam/1e6:.2f}M @ 8B/p) | BF16: {mb_before:.2f} MB")
    jit_phase = "Tek-Fazlı @jax.jit (Baştan 2L [F])" if (is_v2 and not cfg.use_foldable_ffn) else "2-Fazlı @jax.jit"
    ga_str = f" | GA: {grad_accum} (Eff: {batch_size * seq_len * grad_accum // 1024}KB/step)" if grad_accum > 1 else ""
    print(f"Optimizer    : JAX BF16SRMuonHybrid (SR=ON) | {jit_phase}{ga_str} | Steps: {max_steps}")
    print("-" * 98, flush=True)

    @jax.jit
    def jit_train_step(p, s, o, xb, yb, alpha, lr_scale, step_key):
        def _micro_loss(pr, x_m, y_m):
            _, total_loss, main_loss, aux = apply_jax_model(
                args.model, pr, s, cfg, x_m, targets=y_m, alpha=alpha,
                use_mtp=True, return_loop_probs=True, return_logits=(not is_v2),
            )
            return total_loss, (main_loss, aux)

        if grad_accum == 1:
            (_, (main_loss, aux)), grads = jax.value_and_grad(_micro_loss, has_aux=True)(p, xb, yb)
        else:
            init_grads = jax.tree_util.tree_map(jnp.zeros_like, p)
            init_ml = jnp.asarray(0.0, dtype=jnp.float32)
            init_load = jnp.zeros((cfg.num_experts,), dtype=jnp.float32)

            def _accum_body(carry, micro_xy):
                g_acc, ml_acc, load_acc = carry
                xm, ym = micro_xy
                (_, (ml, aux_m)), gm = jax.value_and_grad(_micro_loss, has_aux=True)(p, xm, ym)
                g_acc = jax.tree_util.tree_map(lambda a, b: a + b, g_acc, gm)
                return (g_acc, ml_acc + ml, load_acc + aux_m["avg_expert_load"]), aux_m

            (grads_sum, ml_sum, load_sum), aux_all = jax.lax.scan(
                _accum_body, (init_grads, init_ml, init_load), (xb, yb)
            )
            inv_ga = jnp.asarray(1.0 / float(grad_accum), dtype=jnp.float32)
            grads = jax.tree_util.tree_map(lambda g: (g.astype(jnp.float32) * inv_ga).astype(g.dtype), grads_sum)
            main_loss = ml_sum * inv_ga
            aux = jax.tree_util.tree_map(lambda a: a[-1], aux_all)
            aux["avg_expert_load"] = load_sum * inv_ga

        new_p, new_o = muon_hybrid_step(
            p, grads, o, lr_scale=lr_scale, key=step_key,
            lr=8e-3, momentum=0.95, adam_lr=max_lr, adam_betas=(0.9, 0.95),
            weight_decay=1e-2, use_sr=True, grad_clip=1.0,
        )
        new_s = update_moe_biases_jax(args.model, s, aux["avg_expert_load"], cfg, bias_lr=5e-3)
        return new_p, new_s, new_o, main_loss, aux

    @jax.jit
    def jit_eval_step(p, s, xb, yb, alpha):
        _, _, main_loss, aux = apply_jax_model(
            args.model, p, s, cfg, xb, targets=yb, alpha=alpha,
            use_mtp=False, return_loop_probs=True, return_logits=(not is_v2),
        )
        return main_loss, aux["loop_probs"]

    @jax.jit
    def jit_logits(p, s, xb, alpha):
        logits, _, _, _ = apply_jax_model(
            args.model, p, s, cfg, xb, targets=None, alpha=alpha, use_mtp=False, return_loop_probs=False
        )
        return logits

    def evaluate(p, s, cur_alpha: float, eval_iters: int):
        losses, ldiffs = [], []
        alpha_arr = jnp.asarray(cur_alpha, dtype=jnp.float32)
        for _ in range(eval_iters):
            x_np, y_np = get_batch_np(val_mm, min(batch_size, max(1, (len(val_mm) - seq_len - 2))), seq_len, val_rng)
            ml, lp = jit_eval_step(p, s, jnp.asarray(x_np), jnp.asarray(y_np), alpha_arr)
            losses.append(float(ml))
            if len(lp) >= 2:
                ldiffs.append(float(jnp.sum(jnp.abs(lp[0] - lp[1])) / 2.0))
        mean_loss = sum(losses) / len(losses)
        return mean_loss, mean_loss / math.log(2.0), math.exp(min(mean_loss, 20.0)), (sum(ldiffs) / len(ldiffs) if ldiffs else 0.0)

    bytes_per_step = batch_size * seq_len * grad_accum
    warmup_steps = min(60, max(1, max_steps // 10))
    log_every = max(1, max_steps // 6)

    is_folded = bool(is_v2 and (not cfg.use_foldable_ffn))
    fold_step = None
    fold_err = 0.0
    params_after = params_before
    mb_after = mb_before

    train_time = 0.0
    timed_steps = 0
    interval_active = False
    interval_t0 = 0.0

    prefetcher = AsyncNumpyPrefetcher(train_mm, batch_size, seq_len, grad_accum=grad_accum, seed=42)
    last_main_loss = 0.0
    last_stage_stats = ()

    try:
        for step in range(1, max_steps + 1):
            if is_v2 and (not cfg.use_foldable_ffn):
                alpha = 0.0
            else:
                fold_s1 = int(max_steps * (0.40 if is_v2 else 0.25))
                fold_s2 = int(max_steps * (0.85 if is_v2 else 0.80))
                if step <= fold_s1:
                    alpha = 1.0
                elif step < fold_s2:
                    prog_a = (step - fold_s1) / max(1, fold_s2 - fold_s1)
                    alpha = 0.5 * (1.0 + math.cos(math.pi * prog_a))
                else:
                    alpha = 0.0

            if alpha == 0.0 and not is_folded:
                if interval_active:
                    jax.block_until_ready(params)
                    train_time += time.perf_counter() - interval_t0
                    interval_active = False

                x_chk_np, _ = get_batch_np(val_mm, min(4, batch_size), seq_len, val_rng)
                x_chk = jnp.asarray(x_chk_np)
                zero_a = jnp.asarray(0.0, dtype=jnp.float32)
                log_before = jit_logits(params, state, x_chk, zero_a)
                params, opt_state = fold_params_and_opt(params, opt_state)
                log_after = jit_logits(params, state, x_chk, zero_a)
                fold_err = float(jnp.max(jnp.abs(log_before.astype(jnp.float32) - log_after.astype(jnp.float32))))

                is_folded = True
                fold_step = step
                params_after = count_params_jax(params)
                mb_after = _model_bytes_mb(params)
                print(
                    f">>> Step {step}: alpha=0.0 -> 3->2 FİZİKSEL KATLAMA! FoldErr={fold_err:.4f} | "
                    f"Param: {params_before/1e6:.2f}M ({mb_before:.2f}MB) -> {params_after/1e6:.2f}M ({mb_after:.2f}MB) "
                    f"[-{(1 - params_after/params_before)*100:.1f}%]",
                    flush=True,
                )

            if step <= warmup_steps:
                lr_scale = step / float(warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, max_steps - warmup_steps)
                min_ratio = min_lr / max_lr
                lr_scale = min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

            if is_folded and fold_step is not None and args.fold_warmup > 0:
                since_fold = step - fold_step
                if since_fold < args.fold_warmup:
                    lr_scale *= 0.3 + 0.7 * ((since_fold + 1) / args.fold_warmup)

            xb, yb = prefetcher.next()
            key, step_key = jax.random.split(key)

            # İlk 2 adım JIT derlemesi (warmup hariç tut)
            if step > 2 and not interval_active:
                interval_t0 = time.perf_counter()
                interval_active = True

            params, state, opt_state, main_loss, aux = jit_train_step(
                params, state, opt_state, xb, yb,
                jnp.asarray(alpha, dtype=jnp.float32),
                jnp.asarray(lr_scale, dtype=jnp.float32),
                step_key,
            )
            if step in (1, fold_step):
                jax.block_until_ready(main_loss)

            if step > 2:
                timed_steps += 1

            if step % log_every == 0 or step == 1 or step == max_steps:
                jax.block_until_ready(main_loss)
                if interval_active:
                    train_time += time.perf_counter() - interval_t0
                    interval_active = False

                last_main_loss = float(main_loss)
                last_stage_stats = aux["stage_stats"]
                bps = (timed_steps * bytes_per_step) / train_time if train_time > 0 else 0.0
                val_loss, val_bpb, val_ppl, ldiff = evaluate(params, state, alpha, args.eval_iters)
                fold_tag = "F" if is_folded else "3L"
                speed_str = f"{bps/1000:5.1f}k B/s" if timed_steps > 0 else " compile "
                chunk_log = ""
                if is_v2 and len(last_stage_stats) > 0:
                    parts = []
                    for idx_s, (f_r, ov_r, _) in enumerate(last_stage_stats):
                        rate = max(float(f_r), 1e-6)
                        ovf = float(ov_r) * 100.0
                        prefix = f"S{idx_s+1}:" if len(last_stage_stats) > 1 else ""
                        parts.append(f"{prefix}{1.0/rate:.2f}B(Ovf {ovf:.1f}%)")
                    cmtp_log = f" | CMTP: {float(aux['chunk_mtp_loss']):.3f}" if cfg.chunk_mtp_weight > 0.0 else ""
                    chunk_log = f" | Chunk: {'/'.join(parts)}{cmtp_log}"
                print(
                    f"Step {step:4d}/{max_steps} [{fold_tag}] | a={alpha:.2f} | TrLoss: {last_main_loss:.4f} | "
                    f"ValLoss: {val_loss:.4f} (BPB {val_bpb:.2f}, PPL {val_ppl:5.2f}){chunk_log} | "
                    f"LoopDiff: {ldiff:.3f} | {speed_str}",
                    flush=True,
                )
    finally:
        prefetcher.close()

    if not is_folded:
        params, opt_state = fold_params_and_opt(params, opt_state)
        params_after = count_params_jax(params)
        mb_after = _model_bytes_mb(params)

    val_loss, val_bpb, val_ppl, ldiff = evaluate(params, state, 0.0, args.eval_iters)
    print("-" * 98)
    if is_v2 and (not cfg.use_foldable_ffn):
        fold_info = "Yok (Baştan 2L)"
    else:
        fold_info = f"Step {fold_step}" if fold_step is not None else "Eğitim Sonu"
    print(f"FİNAL ÖZET (JAX Katlama: {fold_info}, Fold Max Err BF16: {fold_err:.4f})")
    print(f"Parametreler : {params_before/1e6:.2f}M ({mb_before:.2f} MB)  -->  {params_after/1e6:.2f}M ({mb_after:.2f} MB)  [-{(1 - params_after/params_before)*100:.1f}%]")
    print(f"Katlanmış Final Val: Loss={val_loss:.4f} | BPB={val_bpb:.2f} | PPL={val_ppl:.2f} | Tur1-Tur2 Farkı={ldiff:.3f}")
    steady_bps = (timed_steps * bytes_per_step) / train_time if train_time > 0 else 0.0
    print(f"Saf Eğitim Hızı (Step 3..{max_steps}): {steady_bps/1000:.1f}k B/s ({train_time:.2f}s / {timed_steps} step)")

    moe_s = state["backbone"]["core"]["moe"] if is_v2 else state["core"]["moe"]
    print(f"MoE Dynamic Bias: {[round(float(b), 3) for b in jax.device_get(moe_s['expert_bias'])]}")
    load_pct = [round(float(v) / 2.0 * 100.0, 1) for v in jax.device_get(moe_s["last_expert_load"])]
    print(f"MoE Uzman Yükü  : {load_pct}  (İdeal = %12.5 her uzman)")

    ckpt_path = args.ckpt or os.path.join(REPO_ROOT, f"tai_slm_{args.model}_jax_folded.npz")
    save_jax_checkpoint(ckpt_path, arch=args.model, cfg=cfg, params=params, state=state, folded=True, dataset=args.data)
    print(f"Kaydedildi   : {ckpt_path}")

    key, gen_key = jax.random.split(key)
    prompt = jnp.asarray([list(b"Once upon a time, there was a little ")], dtype=jnp.int32)
    gen_len = min(120, max(32, seq_len // 2))
    out_idx = generate_jax(args.model, params, state, cfg, prompt, gen_key, max_new_bytes=gen_len, temperature=0.8, top_k=25)
    print(f"\n=== ÜRETİLEN METİN (TAI-SLM {args.model} JAX — {params_after/1e6:.2f}M Katlanmış) ===")
    print(bytes(np.asarray(jax.device_get(out_idx[0]), dtype=np.uint8).tolist()).decode("utf-8", errors="replace"))


if __name__ == "__main__":
    main()
