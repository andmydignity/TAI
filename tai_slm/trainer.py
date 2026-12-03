"""
TAI-SLM Birleşik Eğitim Motoru (PyTorch/Triton & Saf JAX/XLA).
- Backend'e göre lazy import yapar (Torch-only GPU veya JAX-only TPU ortamlarında sorunsuz çalışır).
- Tek API: `TrainConfig` + `train(cfg)` (veya doğrudan `train_torch` / `train_jax`).
"""

import os
import time
import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Optional
import numpy as np

from .data import (
    ByteSource,
    MemmapByteSource,
    open_memmap_splits,
    TorchBatchFeeder,
    JaxBatchFeeder,
    sample_torch_batch,
    sample_jax_batch,
)


@dataclass
class TrainConfig:
    backend: str = "auto"          # "auto" | "torch" | "jax"
    model: str = "v2"              # "v1" | "v2"
    data: str = "data/tinystories_full_eos.bin"
    ckpt: Optional[str] = None
    # Eğitim çizelgesi
    steps: int = 1500
    batch_size: int = 24
    grad_accum: int = 1
    seq_len: int = 512
    max_lr: float = 2.5e-3
    min_lr: float = 2e-4
    muon_lr: float = 8e-3
    weight_decay: float = 1e-2
    fold_warmup: int = 25
    eval_iters: int = 20
    gen_bytes: int = 360
    cuda_graph: bool = True
    seed: int = 42
    # Mimari
    patch_size: int = 16
    target_ratios: str = "4.0"
    ratio_loss_weight: float = 0.03
    chunk_mtp_weight: float = 0.20
    chunk_mtp_horizons: int = 2
    chunk_mtp_bytes: int = 4
    mtp_depth: int = 3
    post_norm: bool = False
    fold: bool = False
    d_local: int = 192
    d_global: int = 256
    n_heads: int = 4
    n_kv_heads: Optional[int] = None
    d_expert: int = 512
    num_experts: int = 8
    top_k: int = 2
    num_loops: int = 2
    use_qk_norm: bool = False
    rope_theta: float = 10000.0
    swa_window: int = 32
    num_core_layers: int = 1
    num_global_layers: int = 2
    moe_bias_lr: float = 5e-3
    moe_bias_cooldown_frac: float = 0.10
    grad_checkpoint: bool = False
    fp8: str = "auto"              # "auto" | "on" | "off" | "emulate"


def resolve_backend(backend: str = "auto") -> str:
    b = str(backend).lower().strip()
    if b in ("torch", "pytorch"):
        return "torch"
    if b == "jax":
        return "jax"
    if b != "auto":
        raise ValueError(f"Desteklenmeyen backend: {backend!r} ('auto', 'torch', 'jax' olmalı)")
    try:
        import torch
        if torch.cuda.is_available():
            return "torch"
    except ImportError:
        pass
    try:
        import jax  # noqa: F401
        return "jax"
    except ImportError:
        return "torch"


def _compute_alpha(step: int, max_steps: int, is_v2: bool, use_foldable_ffn: bool) -> float:
    if is_v2 and (not use_foldable_ffn):
        return 0.0
    fold_s1 = int(max_steps * (0.40 if is_v2 else 0.25))
    fold_s2 = int(max_steps * (0.85 if is_v2 else 0.80))
    if step <= fold_s1:
        return 1.0
    if step < fold_s2:
        prog = (step - fold_s1) / max(1, fold_s2 - fold_s1)
        return 0.5 * (1.0 + math.cos(math.pi * prog))
    return 0.0


def _compute_lr_scale(
    step: int,
    max_steps: int,
    warmup_steps: int,
    min_lr: float,
    max_lr: float,
    is_folded: bool,
    fold_step: Optional[int],
    fold_warmup: int,
) -> float:
    if step <= warmup_steps:
        lr_scale = step / float(warmup_steps)
    else:
        prog = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        min_ratio = min_lr / max_lr
        lr_scale = min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))
    if is_folded and fold_step is not None and fold_warmup > 0:
        since_fold = step - fold_step
        if since_fold < fold_warmup:
            lr_scale *= 0.3 + 0.7 * ((since_fold + 1) / fold_warmup)
    return lr_scale


def _compute_moe_bias_lr(step: int, max_steps: int, base_lr: float, cooldown_frac: float) -> float:
    """Son `%cooldown_frac` adımda MoE bias_lr'yi doğrusal olarak 0.0'a soğutur."""
    if base_lr <= 0.0:
        return 0.0
    frac = max(0.0, min(1.0, float(cooldown_frac)))
    if frac == 0.0:
        return float(base_lr)
    cool_start = int(max_steps * (1.0 - frac))
    if step <= cool_start:
        return float(base_lr)
    denom = max(1, max_steps - cool_start)
    rem = max(0.0, float(max_steps - step) / float(denom))
    return float(base_lr) * rem


def _resolve_sources(
    tcfg: TrainConfig,
    train_source: Optional[ByteSource],
    val_source: Optional[ByteSource],
):
    if train_source is not None and val_source is not None:
        return train_source, val_source, f"{type(train_source).__name__} / {type(val_source).__name__}"
    if train_source is not None:
        return train_source, train_source, f"{type(train_source).__name__}"
    tr_src, va_src = open_memmap_splits(tcfg.data, val_fraction=0.01, seed=tcfg.seed)
    desc = f"{os.path.basename(tcfg.data)} ({len(tr_src)/1e9:.2f} GB train / {len(va_src)/1e6:.1f} MB val, memmap)"
    return tr_src, (val_source if val_source is not None else va_src), desc


# =========================================================
# PyTorch / Triton Backend
# =========================================================
def train_torch(
    tcfg: TrainConfig,
    train_source: Optional[ByteSource] = None,
    val_source: Optional[ByteSource] = None,
) -> dict:
    import torch
    from .model import TAISLMConfig
    from .model_v2 import TAISLMv2Config
    from . import build_model
    from .kernels import BF16SRMuonHybrid, split_muon_adam_params

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(tcfg.seed)
    np.random.seed(tcfg.seed)

    tr_src, va_src, data_desc = _resolve_sources(tcfg, train_source, val_source)
    seq_len = tcfg.seq_len
    batch_size = tcfg.batch_size
    grad_accum = max(1, int(tcfg.grad_accum))
    max_steps = tcfg.steps
    use_cuda_graph = bool(tcfg.cuda_graph) and (device.type == "cuda")
    is_v2 = tcfg.model == "v2"

    if is_v2:
        cfg = TAISLMv2Config(
            vocab_size=256,
            seq_len=seq_len,
            target_ratios=tcfg.target_ratios,
            ratio_loss_weight=tcfg.ratio_loss_weight,
            d_local=tcfg.d_local,
            d_global=tcfg.d_global,
            n_heads=tcfg.n_heads,
            n_kv_heads=tcfg.n_kv_heads,
            d_expert=tcfg.d_expert,
            num_experts=tcfg.num_experts,
            top_k=tcfg.top_k,
            num_loops=tcfg.num_loops,
            mtp_depth=tcfg.mtp_depth,
            chunk_mtp_weight=tcfg.chunk_mtp_weight,
            chunk_mtp_horizons=tcfg.chunk_mtp_horizons,
            chunk_mtp_bytes=tcfg.chunk_mtp_bytes,
            use_post_norm=tcfg.post_norm,
            use_foldable_ffn=tcfg.fold,
            use_qk_norm=tcfg.use_qk_norm,
            rope_theta=tcfg.rope_theta,
            swa_window=tcfg.swa_window,
            num_core_layers=tcfg.num_core_layers,
            num_global_layers=tcfg.num_global_layers,
            grad_checkpoint=tcfg.grad_checkpoint,
        )
    else:
        cfg = TAISLMConfig(
            vocab_size=256,
            seq_len=seq_len,
            patch_size=tcfg.patch_size,
            d_local=tcfg.d_local,
            d_global=tcfg.d_global,
            n_heads=tcfg.n_heads,
            d_expert=tcfg.d_expert,
            num_experts=tcfg.num_experts,
            top_k=tcfg.top_k,
            num_loops=tcfg.num_loops,
            mtp_depth=3,
        )

    model = build_model(tcfg.model, cfg).to(device=device, dtype=torch.bfloat16)
    fp8_mode = model.enable_fp8_training(tcfg.fp8)
    if use_cuda_graph:
        model.set_dual_stream(False)

    params_before = sum(p.numel() for p in model.parameters())
    mb_before = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    muon_params, adam_params = split_muon_adam_params(model)
    n_muon = sum(p.numel() for p in muon_params)
    n_adam = sum(p.numel() for p in adam_params)

    print(f"Backend      : PyTorch/Triton ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"Veri Kaynağı : {data_desc}")
    if is_v2:
        caps = [st.m_cap for st in model.stages]
        cmtp_hdr = (
            f", ChunkMTP(w={cfg.chunk_mtp_weight:g}, H={cfg.chunk_mtp_horizons}, K={cfg.chunk_mtp_bytes})"
            if cfg.chunk_mtp_weight > 0.0
            else ""
        )
        conv_tag = "2x" if cfg.use_second_conv else "1x"
        norm_tag = "SandwichNorm" if cfg.use_post_norm else "PreNorm"
        ffn_tag = "3->2 Fold" if cfg.use_foldable_ffn else "2L-FFN"
        mtp_tag = "Byte-MTP" if cfg.mtp_depth > 1 else "NoByteMTP"
        gqa_tag = f"GQA {cfg.n_heads}:{cfg.n_kv_heads}" if (cfg.n_kv_heads is not None and cfg.n_kv_heads != cfg.n_heads) else f"MHA {cfg.n_heads}"
        qk_tag = ", QK-Norm" if cfg.use_qk_norm else ""
        depth_tag = f", {cfg.num_core_layers}xCore/{cfg.num_global_layers}xGlob" if (cfg.num_core_layers != 1 or cfg.num_global_layers != 2) else ""
        ckpt_tag = ", GradCkpt" if cfg.grad_checkpoint else ""
        print(f"Model        : TAI-SLM v2 (H-Net ratios={cfg.target_ratios}, M_cap={caps}, {seq_len}B ctx, T={cfg.num_loops} Loop, {conv_tag}ShortConv+SWA-{cfg.swa_window}, {gqa_tag}{qk_tag}{depth_tag}, {cfg.num_experts}E Top-{cfg.top_k}, {mtp_tag}{cmtp_hdr}, {norm_tag}, {ffn_tag}{ckpt_tag})")
    else:
        print(f"Model        : TAI-SLM v1.1 ({tcfg.patch_size}B BLT, {seq_len}B ctx, T={cfg.num_loops} Loop, 2xShortConv+SWA, {cfg.num_experts}E Top-{cfg.top_k}, Byte-MTP)")
    print(f"Eğitim Param : {params_before / 1e6:.2f}M (Muon: {n_muon/1e6:.2f}M @ 4B/p | AdamW: {n_adam/1e6:.2f}M @ 8B/p) | BF16: {mb_before:.2f} MB")
    if not use_cuda_graph:
        cg_str = "OFF (Eager)"
    elif is_v2 and (not cfg.use_foldable_ffn):
        cg_str = "ON (Tek-Faz: Baştan 2L [F])"
    else:
        cg_str = "ON (2-Faz: [3L] + Katlanmış [F])"
    ga_str = f" | GA: {grad_accum} (Eff: {batch_size * seq_len * grad_accum // 1024}KB/step)" if grad_accum > 1 else ""
    fp8_str = f" | FP8: {fp8_mode}" if fp8_mode != "off" else ""
    print(f"Optimizer    : BF16SRMuonHybrid (SR=ON) | CUDA Graph: {cg_str}{fp8_str}{ga_str} | Steps: {max_steps}")
    print("-" * 98, flush=True)

    @torch.no_grad()
    def evaluate(eval_iters: int):
        model.eval()
        losses, loop_diffs = [], []
        for _ in range(eval_iters):
            xb_e, yb_e = sample_torch_batch(va_src, batch_size, seq_len, device=device)
            if is_v2:
                _, _, ml, lp = model(xb_e, yb_e, use_mtp=False, return_loop_probs=True, return_logits=False)
            else:
                _, _, ml, lp = model(xb_e, yb_e, use_mtp=False, return_loop_probs=True)
            losses.append(ml.item())
            if len(lp) >= 2:
                loop_diffs.append((lp[0] - lp[1]).abs().sum().item() / 2.0)
        model.train()
        mean_loss = sum(losses) / len(losses)
        return mean_loss, mean_loss / math.log(2.0), math.exp(min(mean_loss, 20.0)), (sum(loop_diffs) / len(loop_diffs) if loop_diffs else 0.0)

    opt = BF16SRMuonHybrid(
        muon_params, adam_params,
        lr=tcfg.muon_lr, momentum=0.95,
        adam_lr=tcfg.max_lr, adam_betas=(0.9, 0.95),
        weight_decay=tcfg.weight_decay, use_sr=True,
    )

    static_xb = torch.empty((batch_size, seq_len), dtype=torch.long, device=device)
    static_yb = torch.empty((batch_size, seq_len), dtype=torch.long, device=device)
    static_main_loss = torch.empty((), dtype=torch.float32, device=device)
    accum_scale = 1.0 / float(grad_accum)

    def run_micro_step():
        if is_v2:
            _, loss, main_loss, _ = model(static_xb, static_yb, use_mtp=True, return_logits=False)
        else:
            _, loss, main_loss, _ = model(static_xb, static_yb, use_mtp=True)
        static_main_loss.add_(main_loss, alpha=accum_scale)
        (loss * accum_scale).backward()

    def run_opt_step():
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_moe_biases()

    def run_eager_step():
        opt.zero_grad(set_to_none=False)
        if is_v2:
            _, loss, main_loss, _ = model(static_xb, static_yb, use_mtp=True, return_logits=False)
        else:
            _, loss, main_loss, _ = model(static_xb, static_yb, use_mtp=True)
        static_main_loss.copy_(main_loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_moe_biases()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    bytes_per_step = batch_size * seq_len * grad_accum
    warmup_steps = min(60, max(1, max_steps // 10))
    log_every = max(1, max_steps // 6)

    is_folded = bool(is_v2 and (not cfg.use_foldable_ffn))
    fold_step = None
    fold_err = 0.0
    params_after = params_before
    mb_after = mb_before

    graph = None
    graph_micro = None
    graph_opt = None
    graph_stream = torch.cuda.Stream() if use_cuda_graph else None
    eager_steps_left = 3 if use_cuda_graph else 0
    train_time = 0.0
    timed_steps = 0
    interval_active = False
    interval_t0 = 0.0

    prefetcher = TorchBatchFeeder(tr_src, batch_size, seq_len, device=device)
    try:
        for step in range(1, max_steps + 1):
            alpha = _compute_alpha(step, max_steps, is_v2, getattr(cfg, "use_foldable_ffn", True))

            if alpha == 0.0 and not is_folded:
                if interval_active:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    train_time += time.perf_counter() - interval_t0
                    interval_active = False

                if use_cuda_graph:
                    torch.cuda.synchronize()
                    graph = None
                    graph_micro = None
                    graph_opt = None
                    opt.set_graph_mode(False)

                model.set_fold_anneal(0.0)
                model.eval()
                xb_chk, _ = sample_torch_batch(va_src, min(8, batch_size), seq_len, device=device)
                with torch.no_grad():
                    logits_before, _, _, _ = model(xb_chk, targets=None, use_mtp=False)
                model.fold_all()
                with torch.no_grad():
                    logits_after, _, _, _ = model(xb_chk, targets=None, use_mtp=False)
                    fold_err = (logits_before.float() - logits_after.float()).abs().max().item()
                model.train()

                new_muon, new_adam = split_muon_adam_params(model)
                opt.rebuild_params(new_muon, new_adam)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                if use_cuda_graph:
                    eager_steps_left = 2

                is_folded = True
                fold_step = step
                params_after = sum(p.numel() for p in model.parameters())
                mb_after = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
                print(
                    f">>> Step {step}: alpha=0.0 -> 3->2 FİZİKSEL KATLAMA! FoldErr={fold_err:.4f} | "
                    f"Param: {params_before/1e6:.2f}M ({mb_before:.2f}MB) -> {params_after/1e6:.2f}M ({mb_after:.2f}MB) "
                    f"[-{(1 - params_after/params_before)*100:.1f}%]",
                    flush=True,
                )
            elif not is_folded:
                model.set_fold_anneal(alpha)

            lr_scale = _compute_lr_scale(
                step, max_steps, warmup_steps, tcfg.min_lr, tcfg.max_lr,
                is_folded, fold_step, tcfg.fold_warmup,
            )
            opt.set_lr_scale(lr_scale)
            model.set_moe_bias_lr(
                _compute_moe_bias_lr(step, max_steps, tcfg.moe_bias_lr, tcfg.moe_bias_cooldown_frac)
            )

            if step > 4 and not interval_active:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                interval_t0 = time.perf_counter()
                interval_active = True

            if grad_accum == 1:
                xb, yb = prefetcher.next()
                static_xb.copy_(xb, non_blocking=True)
                static_yb.copy_(yb, non_blocking=True)

                if not use_cuda_graph:
                    run_eager_step()
                elif eager_steps_left > 0:
                    graph_stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(graph_stream):
                        run_eager_step()
                    torch.cuda.current_stream().wait_stream(graph_stream)
                    eager_steps_left -= 1
                else:
                    if graph is None:
                        torch.cuda.synchronize()
                        opt.set_graph_mode(True)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=graph_stream):
                            run_eager_step()
                        print(f">>> Step {step}: CUDA Graph yakalandı ({'Katlanmış [F]' if is_folded else '3-Katmanlı [3L]'})!", flush=True)
                    graph.replay()
            else:
                if (not use_cuda_graph) or eager_steps_left > 0:
                    if use_cuda_graph:
                        graph_stream.wait_stream(torch.cuda.current_stream())
                        ctx = torch.cuda.stream(graph_stream)
                    else:
                        ctx = nullcontext()
                    with ctx:
                        opt.zero_grad(set_to_none=False)
                        static_main_loss.zero_()
                        for _ in range(grad_accum):
                            xb, yb = prefetcher.next()
                            static_xb.copy_(xb, non_blocking=True)
                            static_yb.copy_(yb, non_blocking=True)
                            run_micro_step()
                        run_opt_step()
                    if use_cuda_graph:
                        torch.cuda.current_stream().wait_stream(graph_stream)
                        eager_steps_left -= 1
                else:
                    if graph_micro is None:
                        torch.cuda.synchronize()
                        opt.set_graph_mode(True)
                        opt.zero_grad(set_to_none=False)
                        static_main_loss.zero_()
                        xb, yb = prefetcher.next()
                        static_xb.copy_(xb, non_blocking=True)
                        static_yb.copy_(yb, non_blocking=True)
                        graph_micro = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph_micro, stream=graph_stream):
                            run_micro_step()
                        for _ in range(grad_accum - 1):
                            xb, yb = prefetcher.next()
                            static_xb.copy_(xb, non_blocking=True)
                            static_yb.copy_(yb, non_blocking=True)
                            graph_micro.replay()
                        for c_blk in (model.cores if is_v2 else [model.core]):
                            if hasattr(c_blk, "moe") and c_blk.moe._accum_steps > 0:
                                c_blk.moe._accum_steps *= grad_accum
                        graph_opt = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph_opt, stream=graph_stream):
                            run_opt_step()
                        print(f">>> Step {step}: CUDA Graph yakalandı (GA={grad_accum}, {'Katlanmış [F]' if is_folded else '3-Katmanlı [3L]'})!", flush=True)
                    else:
                        opt.zero_grad(set_to_none=False)
                        static_main_loss.zero_()
                        for _ in range(grad_accum):
                            xb, yb = prefetcher.next()
                            static_xb.copy_(xb, non_blocking=True)
                            static_yb.copy_(yb, non_blocking=True)
                            graph_micro.replay()
                        graph_opt.replay()

            if step > 4:
                timed_steps += 1

            if step % log_every == 0 or step == 1 or step == max_steps:
                if interval_active:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    train_time += time.perf_counter() - interval_t0
                    interval_active = False
                elif device.type == "cuda":
                    torch.cuda.synchronize()

                bps = (timed_steps * bytes_per_step) / train_time if train_time > 0 else 0.0
                val_loss, val_bpb, val_ppl, ldiff = evaluate(tcfg.eval_iters)
                peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0
                fold_tag = "F" if is_folded else "3L"
                speed_str = f"{bps/1000:5.1f}k B/s" if timed_steps > 0 else " warmup "
                chunk_log = ""
                if is_v2:
                    parts = []
                    for st_idx, st in enumerate(model.stages):
                        rate = max(st.last_boundary_rate.item(), 1e-6)
                        ovf = st.last_overflow_rate.item() * 100.0
                        prefix = f"S{st_idx + 1}:" if len(model.stages) > 1 else ""
                        parts.append(f"{prefix}{1.0 / rate:.2f}B(Ovf {ovf:.1f}%)")
                    cmtp_log = f" | CMTP: {model.last_chunk_mtp_loss.item():.3f}" if cfg.chunk_mtp_weight > 0.0 else ""
                    chunk_log = f" | Chunk: {'/'.join(parts)}{cmtp_log}"
                print(
                    f"Step {step:4d}/{max_steps} [{fold_tag}] | a={alpha:.2f} | TrLoss: {static_main_loss.item():.4f} | "
                    f"ValLoss: {val_loss:.4f} (BPB {val_bpb:.2f}, PPL {val_ppl:5.2f}){chunk_log} | "
                    f"LoopDiff: {ldiff:.3f} | {speed_str} | VRAM: {peak_mb:4.0f}MB",
                    flush=True,
                )
    finally:
        prefetcher.close()

    if not is_folded:
        model.eval()
        xb_chk, _ = sample_torch_batch(va_src, min(8, batch_size), seq_len, device=device)
        with torch.no_grad():
            logits_before, _, _, _ = model(xb_chk, targets=None, use_mtp=False)
        model.fold_all()
        with torch.no_grad():
            logits_after, _, _, _ = model(xb_chk, targets=None, use_mtp=False)
            fold_err = (logits_before.float() - logits_after.float()).abs().max().item()
        params_after = sum(p.numel() for p in model.parameters())
        mb_after = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)

    val_loss, val_bpb, val_ppl, ldiff = evaluate(max(tcfg.eval_iters, 30))
    print("-" * 98)
    fold_info = "Yok (Baştan 2L)" if (is_v2 and not cfg.use_foldable_ffn) else (f"Step {fold_step}" if fold_step is not None else "Eğitim Sonu")
    print(f"FİNAL ÖZET (Katlama: {fold_info}, Fold Max Err BF16: {fold_err:.4f})")
    print(f"Parametreler : {params_before/1e6:.2f}M ({mb_before:.2f} MB)  -->  {params_after/1e6:.2f}M ({mb_after:.2f} MB)  [-{(1 - params_after/params_before)*100:.1f}%]")
    print(f"Katlanmış Final Val: Loss={val_loss:.4f} | BPB={val_bpb:.2f} | PPL={val_ppl:.2f} | Tur1-Tur2 Farkı={ldiff:.3f}")
    steady_bps = (timed_steps * bytes_per_step) / train_time if train_time > 0 else 0.0
    print(f"Saf Eğitim Hızı (Step 5..{max_steps}): {steady_bps/1000:.1f}k B/s ({train_time:.2f}s / {timed_steps} step)")
    print(f"MoE Dynamic Bias: {[round(b, 3) for b in model.core.moe.expert_bias.tolist()]}")
    load_pct = [round(v / float(cfg.top_k) * 100.0, 1) for v in model.core.moe.last_expert_load.tolist()]
    print(f"MoE Uzman Yükü  : {load_pct}  (İdeal = %{100.0/cfg.num_experts:.1f} her uzman)")

    if tcfg.ckpt is not None:
        ckpt_path = tcfg.ckpt
    elif is_v2:
        cmtp_suf = "" if cfg.chunk_mtp_weight > 0.0 else "_nocmtp"
        ckpt_path = f"tai_slm_v2_bf16_folded{cmtp_suf}.pt" if seq_len == 512 else f"tai_slm_v2_bf16_folded_{seq_len}b{cmtp_suf}.pt"
    else:
        ckpt_path = "tai_slm_bf16_folded.pt" if tcfg.patch_size == 16 else f"tai_slm_bf16_folded_p{tcfg.patch_size}.pt"
    ckpt_dir = os.path.dirname(os.path.abspath(ckpt_path))
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
    torch.save({
        "arch": tcfg.model,
        "model": model.state_dict(),
        "folded": True,
        "dataset": tcfg.data,
        "config": cfg.to_dict(),
    }, ckpt_path)

    if tcfg.gen_bytes > 0:
        idx = torch.tensor([list(b"Once upon a time, there was a little ")], dtype=torch.long, device=device)
        out_idx = model.generate(idx, max_new_bytes=tcfg.gen_bytes, temperature=0.8, top_k=25)
        ver_label = "TAI-SLM v2" if is_v2 else "TAI-SLM v1.1"
        print(f"\n=== ÜRETİLEN HİKÂYE ({ver_label} — {params_after/1e6:.2f}M BF16 Katlanmış) ===")
        print(bytes(out_idx[0].tolist()).decode("utf-8", errors="replace"))

    return {"val_loss": val_loss, "val_bpb": val_bpb, "val_ppl": val_ppl, "bps": steady_bps, "ckpt": ckpt_path}


# =========================================================
# Saf JAX / XLA Backend (TPU v6e / GPU / CPU)
# =========================================================
def train_jax(
    tcfg: TrainConfig,
    train_source: Optional[ByteSource] = None,
    val_source: Optional[ByteSource] = None,
) -> dict:
    import jax
    import jax.numpy as jnp
    from .jax_slm import (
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
        detect_jax_fp8_mode,
    )
    from .ckpt_convert import save_jax_checkpoint

    def _walk_count_muon_adam(p_tree):
        n_m, n_a = 0, 0

        def _rec(node, prefix=""):
            nonlocal n_m, n_a
            if isinstance(node, dict):
                for k, v in node.items():
                    _rec(v, f"{prefix}.{k}" if prefix else str(k))
            else:
                if is_muon_param(prefix, node):
                    n_m += int(node.size)
                else:
                    n_a += int(node.size)

        _rec(p_tree)
        return n_m, n_a

    def _model_bytes_mb(p_tree) -> float:
        return sum(int(x.size) * np.dtype(x.dtype).itemsize for x in jax.tree_util.tree_leaves(p_tree)) / (1024 ** 2)

    is_v2 = tcfg.model == "v2"
    tr_src, va_src, data_desc = _resolve_sources(tcfg, train_source, val_source)

    max_steps = tcfg.steps
    batch_size = tcfg.batch_size
    grad_accum = max(1, int(tcfg.grad_accum))
    seq_len = tcfg.seq_len

    if is_v2:
        cfg_in = JaxV2Config(
            vocab_size=256,
            seq_len=seq_len,
            target_ratios=tcfg.target_ratios,
            ratio_loss_weight=tcfg.ratio_loss_weight,
            d_local=tcfg.d_local,
            d_global=tcfg.d_global,
            n_heads=tcfg.n_heads,
            n_kv_heads=tcfg.n_kv_heads,
            d_expert=tcfg.d_expert,
            num_experts=tcfg.num_experts,
            top_k=tcfg.top_k,
            num_loops=tcfg.num_loops,
            mtp_depth=tcfg.mtp_depth,
            chunk_mtp_weight=tcfg.chunk_mtp_weight,
            chunk_mtp_horizons=tcfg.chunk_mtp_horizons,
            chunk_mtp_bytes=tcfg.chunk_mtp_bytes,
            use_post_norm=tcfg.post_norm,
            use_foldable_ffn=tcfg.fold,
            use_qk_norm=tcfg.use_qk_norm,
            rope_theta=tcfg.rope_theta,
            swa_window=tcfg.swa_window,
            num_core_layers=tcfg.num_core_layers,
            num_global_layers=tcfg.num_global_layers,
            grad_checkpoint=tcfg.grad_checkpoint,
        )
    else:
        cfg_in = JaxV1Config(
            vocab_size=256,
            seq_len=seq_len,
            patch_size=tcfg.patch_size,
            d_local=tcfg.d_local,
            d_global=tcfg.d_global,
            n_heads=tcfg.n_heads,
            d_expert=tcfg.d_expert,
            num_experts=tcfg.num_experts,
            top_k=tcfg.top_k,
            num_loops=tcfg.num_loops,
            mtp_depth=3,
        )

    key = jax.random.PRNGKey(tcfg.seed)
    key, init_key = jax.random.split(key)
    (params, state), cfg = init_jax_model(tcfg.model, cfg_in, init_key, dtype=jnp.bfloat16)
    opt_state = init_muon_hybrid_state(params)

    params_before = count_params_jax(params)
    mb_before = _model_bytes_mb(params)
    n_muon, n_adam = _walk_count_muon_adam(params)

    devs = jax.devices()
    print(f"Backend      : JAX/XLA ({devs[0]}, {devs[0].platform.upper()}, adet={len(devs)})")
    print(f"Veri Kaynağı : {data_desc}")
    if is_v2:
        caps, cl = [], seq_len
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
        gqa_tag = f"GQA {cfg.n_heads}:{cfg.n_kv_heads}" if (cfg.n_kv_heads is not None and cfg.n_kv_heads != cfg.n_heads) else f"MHA {cfg.n_heads}"
        qk_tag = ", QK-Norm" if cfg.use_qk_norm else ""
        depth_tag = f", {cfg.num_core_layers}xCore/{cfg.num_global_layers}xGlob" if (cfg.num_core_layers != 1 or cfg.num_global_layers != 2) else ""
        ckpt_tag = ", GradCkpt" if cfg.grad_checkpoint else ""
        print(f"Model        : TAI-SLM v2 JAX (H-Net ratios={cfg.target_ratios}, M_cap={caps}, seq={seq_len}, T={cfg.num_loops} Loop, {conv_tag}ShortConv+SWA-{cfg.swa_window}, {gqa_tag}{qk_tag}{depth_tag}, {cfg.num_experts}E Top-{cfg.top_k}, {mtp_tag}{cmtp_hdr}, {norm_tag}, {ffn_tag}{ckpt_tag})")
    else:
        print(f"Model        : TAI-SLM v1.1 JAX ({cfg.patch_size}B BLT, seq={seq_len}, T={cfg.num_loops} Loop, {cfg.num_experts}E Top-{cfg.top_k})")
    print(f"Eğitim Param : {params_before/1e6:.2f}M (Muon: {n_muon/1e6:.2f}M @ 4B/p | AdamW: {n_adam/1e6:.2f}M @ 8B/p) | BF16: {mb_before:.2f} MB")
    fp8_mode = detect_jax_fp8_mode(tcfg.fp8)
    use_fp8 = fp8_mode != "off"
    jit_phase = "Tek-Fazlı @jax.jit (Baştan 2L [F])" if (is_v2 and not cfg.use_foldable_ffn) else "2-Fazlı @jax.jit"
    ga_str = f" | GA: {grad_accum} (Eff: {batch_size * seq_len * grad_accum // 1024}KB/step)" if grad_accum > 1 else ""
    fp8_str = f" | FP8: {fp8_mode}" if use_fp8 else ""
    print(f"Optimizer    : JAX BF16SRMuonHybrid (SR=ON) | {jit_phase}{fp8_str}{ga_str} | Steps: {max_steps}")
    print("-" * 98, flush=True)

    @jax.jit
    def jit_train_step(p, s, o, xb, yb, alpha, lr_scale, bias_lr, step_key):
        def _micro_loss(pr, x_m, y_m):
            _, total_loss, main_loss, aux = apply_jax_model(
                tcfg.model, pr, s, cfg, x_m, targets=y_m, alpha=alpha,
                use_mtp=True, return_loop_probs=True, return_logits=(not is_v2),
                fp8_train=use_fp8,
            )
            return total_loss, (main_loss, aux)

        n_cores = cfg.num_core_layers if is_v2 else 1
        if grad_accum == 1:
            (_, (main_loss, aux)), grads = jax.value_and_grad(_micro_loss, has_aux=True)(p, xb, yb)
        else:
            init_grads = jax.tree_util.tree_map(jnp.zeros_like, p)
            init_ml = jnp.asarray(0.0, dtype=jnp.float32)
            init_load = jnp.zeros((cfg.num_experts,), dtype=jnp.float32)
            init_all_loads = jnp.zeros((n_cores, cfg.num_experts), dtype=jnp.float32)

            def _accum_body(carry, micro_xy):
                g_acc, ml_acc, load_acc, all_loads_acc = carry
                xm, ym = micro_xy
                (_, (ml, aux_m)), gm = jax.value_and_grad(_micro_loss, has_aux=True)(p, xm, ym)
                g_acc = jax.tree_util.tree_map(lambda a, b: a + b, g_acc, gm)
                m_all_loads = aux_m.get("all_expert_loads", aux_m["avg_expert_load"][None, :])
                return (
                    g_acc,
                    ml_acc + ml,
                    load_acc + aux_m["avg_expert_load"],
                    all_loads_acc + m_all_loads,
                ), aux_m

            (grads_sum, ml_sum, load_sum, all_loads_sum), aux_all = jax.lax.scan(
                _accum_body, (init_grads, init_ml, init_load, init_all_loads), (xb, yb)
            )
            inv_ga = jnp.asarray(1.0 / float(grad_accum), dtype=jnp.float32)
            grads = jax.tree_util.tree_map(lambda g: (g.astype(jnp.float32) * inv_ga).astype(g.dtype), grads_sum)
            main_loss = ml_sum * inv_ga
            aux = jax.tree_util.tree_map(lambda a: a[-1], aux_all)
            aux["avg_expert_load"] = load_sum * inv_ga
            aux["all_expert_loads"] = all_loads_sum * inv_ga

        new_p, new_o = muon_hybrid_step(
            p, grads, o, lr_scale=lr_scale, key=step_key,
            lr=tcfg.muon_lr, momentum=0.95, adam_lr=tcfg.max_lr, adam_betas=(0.9, 0.95),
            weight_decay=tcfg.weight_decay, use_sr=True, grad_clip=1.0,
        )
        new_s = update_moe_biases_jax(
            tcfg.model,
            s,
            aux["avg_expert_load"],
            cfg,
            bias_lr=bias_lr,
            all_loads=aux.get("all_expert_loads"),
        )
        return new_p, new_s, new_o, main_loss, aux

    @jax.jit
    def jit_eval_step(p, s, xb, yb, alpha):
        _, _, main_loss, aux = apply_jax_model(
            tcfg.model, p, s, cfg, xb, targets=yb, alpha=alpha,
            use_mtp=False, return_loop_probs=True, return_logits=(not is_v2),
        )
        return main_loss, aux["loop_probs"]

    @jax.jit
    def jit_logits(p, s, xb, alpha):
        logits, _, _, _ = apply_jax_model(
            tcfg.model, p, s, cfg, xb, targets=None, alpha=alpha, use_mtp=False, return_loop_probs=False
        )
        return logits

    def evaluate(p, s, cur_alpha: float, eval_iters: int):
        losses, ldiffs = [], []
        alpha_arr = jnp.asarray(cur_alpha, dtype=jnp.float32)
        for _ in range(eval_iters):
            xb_e, yb_e = sample_jax_batch(va_src, batch_size, seq_len)
            ml, lp = jit_eval_step(p, s, xb_e, yb_e, alpha_arr)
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

    prefetcher = JaxBatchFeeder(tr_src, batch_size, seq_len, grad_accum=grad_accum)
    try:
        for step in range(1, max_steps + 1):
            alpha = _compute_alpha(step, max_steps, is_v2, getattr(cfg, "use_foldable_ffn", True))

            if alpha == 0.0 and not is_folded:
                if interval_active:
                    jax.block_until_ready(params)
                    train_time += time.perf_counter() - interval_t0
                    interval_active = False

                x_chk, _ = sample_jax_batch(va_src, min(4, batch_size), seq_len)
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

            lr_scale = _compute_lr_scale(
                step, max_steps, warmup_steps, tcfg.min_lr, tcfg.max_lr,
                is_folded, fold_step, tcfg.fold_warmup,
            )
            bias_lr = _compute_moe_bias_lr(
                step, max_steps, tcfg.moe_bias_lr, tcfg.moe_bias_cooldown_frac
            )

            xb, yb = prefetcher.next()
            key, step_key = jax.random.split(key)

            if step > 2 and not interval_active:
                interval_t0 = time.perf_counter()
                interval_active = True

            params, state, opt_state, main_loss, aux = jit_train_step(
                params, state, opt_state, xb, yb,
                jnp.asarray(alpha, dtype=jnp.float32),
                jnp.asarray(lr_scale, dtype=jnp.float32),
                jnp.asarray(bias_lr, dtype=jnp.float32),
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
                val_loss, val_bpb, val_ppl, ldiff = evaluate(params, state, alpha, tcfg.eval_iters)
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

    val_loss, val_bpb, val_ppl, ldiff = evaluate(params, state, 0.0, tcfg.eval_iters)
    print("-" * 98)
    fold_info = "Yok (Baştan 2L)" if (is_v2 and not cfg.use_foldable_ffn) else (f"Step {fold_step}" if fold_step is not None else "Eğitim Sonu")
    print(f"FİNAL ÖZET (JAX Katlama: {fold_info}, Fold Max Err BF16: {fold_err:.4f})")
    print(f"Parametreler : {params_before/1e6:.2f}M ({mb_before:.2f} MB)  -->  {params_after/1e6:.2f}M ({mb_after:.2f} MB)  [-{(1 - params_after/params_before)*100:.1f}%]")
    print(f"Katlanmış Final Val: Loss={val_loss:.4f} | BPB={val_bpb:.2f} | PPL={val_ppl:.2f} | Tur1-Tur2 Farkı={ldiff:.3f}")
    steady_bps = (timed_steps * bytes_per_step) / train_time if train_time > 0 else 0.0
    print(f"Saf Eğitim Hızı (Step 3..{max_steps}): {steady_bps/1000:.1f}k B/s ({train_time:.2f}s / {timed_steps} step)")

    moe_s = state["backbone"]["core"]["moe"] if is_v2 else state["core"]["moe"]
    print(f"MoE Dynamic Bias: {[round(float(b), 3) for b in jax.device_get(moe_s['expert_bias'])]}")
    load_pct = [round(float(v) / float(cfg.top_k) * 100.0, 1) for v in jax.device_get(moe_s["last_expert_load"])]
    print(f"MoE Uzman Yükü  : {load_pct}  (İdeal = %{100.0/cfg.num_experts:.1f} her uzman)")

    ckpt_path = tcfg.ckpt or f"tai_slm_{tcfg.model}_jax_folded.npz"
    save_jax_checkpoint(ckpt_path, arch=tcfg.model, cfg=cfg, params=params, state=state, folded=True, dataset=tcfg.data)
    print(f"Kaydedildi   : {ckpt_path}")

    if tcfg.gen_bytes > 0:
        key, gen_key = jax.random.split(key)
        prompt = jnp.asarray([list(b"Once upon a time, there was a little ")], dtype=jnp.int32)
        gen_len = min(tcfg.gen_bytes, max(32, seq_len // 2))
        out_idx = generate_jax(tcfg.model, params, state, cfg, prompt, gen_key, max_new_bytes=gen_len, temperature=0.8, top_k=25)
        print(f"\n=== ÜRETİLEN METİN (TAI-SLM {tcfg.model} JAX — {params_after/1e6:.2f}M Katlanmış) ===")
        print(bytes(np.asarray(jax.device_get(out_idx[0]), dtype=np.uint8).tolist()).decode("utf-8", errors="replace"))

    return {"val_loss": val_loss, "val_bpb": val_bpb, "val_ppl": val_ppl, "bps": steady_bps, "ckpt": ckpt_path}


def train(
    cfg: TrainConfig,
    train_source: Optional[ByteSource] = None,
    val_source: Optional[ByteSource] = None,
) -> dict:
    """Backend'i otomatik (veya açık) seçip ilgili eğitim döngüsünü çalıştırır."""
    backend = resolve_backend(cfg.backend)
    if backend == "jax":
        return train_jax(cfg, train_source=train_source, val_source=val_source)
    return train_torch(cfg, train_source=train_source, val_source=val_source)
