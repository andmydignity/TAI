"""
TAI-SLM Birleşik Eğitim Motoru (PyTorch/Triton & Saf JAX/XLA).
- Backend'e göre lazy import yapar (Torch-only GPU veya JAX-only TPU ortamlarında sorunsuz çalışır).
- Tek API: `TrainConfig` + `train(cfg)` (veya doğrudan `train_torch` / `train_jax`).
"""

import os
import json
import time
import math
import shutil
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
    eos_id: Optional[int] = 0      # EOS byte ID'sinde doküman izolasyonu / context flush (None veya <0: kapalı)
    fp8: str = "auto"              # "auto" | "on" | "off" | "emulate"
    jax_devices: int = 0           # 0 -> otomatik (gcd(batch_size, n_avail)); >0 -> tam N cihaz (DP/FSDP)
    jax_sharding: str = "auto"     # "auto" (>=100M param FSDP, kucuk DP) | "dp" | "fsdp"
    # Checkpointleme (Colab / Drive güvenli) ve canlı loglama
    save_dir: Optional[str] = None
    save_every: int = 0
    keep_last: int = 3
    resume: Optional[str] = None   # Yol veya "auto" (<save_dir>/latest.* veya --ckpt)
    log_every: int = 0             # 0 -> max(1, steps // 6)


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


def _atomic_torch_save(obj, path: str) -> None:
    import torch
    abs_path = os.path.abspath(path)
    d = os.path.dirname(abs_path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp_path = f"{abs_path}.tmp"
    try:
        with open(tmp_path, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, abs_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _copy_atomic(src_path: str, dst_path: str) -> None:
    abs_dst = os.path.abspath(dst_path)
    d = os.path.dirname(abs_dst)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp_dst = f"{abs_dst}.tmp"
    try:
        shutil.copy2(src_path, tmp_dst)
        with open(tmp_dst, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp_dst, abs_dst)
    except Exception:
        if os.path.exists(tmp_dst):
            try:
                os.remove(tmp_dst)
            except OSError:
                pass
        raise


def _rotate_step_checkpoints(save_dir: Optional[str], ext: str, keep_last: int) -> None:
    if not save_dir or keep_last <= 0 or not os.path.isdir(save_dir):
        return
    suffix = f".{ext}"
    files = sorted(
        f for f in os.listdir(save_dir)
        if f.startswith("step_") and f.endswith(suffix)
    )
    excess = len(files) - int(keep_last)
    for fname in files[:max(0, excess)]:
        try:
            os.remove(os.path.join(save_dir, fname))
        except OSError:
            pass


def _resolve_resume_path(tcfg: TrainConfig, ext: str) -> Optional[str]:
    res = tcfg.resume
    if res is None or str(res).strip() == "":
        return None
    r_str = str(res).strip()
    if r_str.lower() == "auto":
        candidates = []
        if tcfg.save_dir:
            candidates.append(os.path.join(tcfg.save_dir, f"latest.{ext}"))
        if tcfg.ckpt:
            candidates.append(tcfg.ckpt)
        for cand in candidates:
            if cand and os.path.isfile(cand):
                return cand
        return None
    if os.path.isfile(r_str):
        return r_str
    raise FileNotFoundError(f"Resume checkpoint bulunamadı: {r_str}")


def _compute_moe_stats(loads_per_core, biases_per_core, top_k: int, num_experts: int) -> list:
    n_e = max(1, int(num_experts))
    k_val = max(1.0, float(top_k))
    ideal = 100.0 / float(n_e)
    max_ent = math.log(n_e) if n_e > 1 else 1.0
    stats = []
    for idx, (loads, biases) in enumerate(zip(loads_per_core, biases_per_core)):
        raw_l = [max(0.0, float(v)) for v in loads]
        pcts = [v / k_val * 100.0 for v in raw_l]
        tot_l = sum(raw_l)
        if tot_l > 0.0 and n_e > 1:
            h_val = -sum((v / tot_l) * math.log(max(v / tot_l, 1e-12)) for v in raw_l if v > 0.0)
            h_norm = max(0.0, min(1.0, h_val / max_ent))
        else:
            h_norm = 1.0
        min_p = min(pcts) if pcts else 0.0
        max_p = max(pcts) if pcts else 0.0
        b_floats = [float(b) for b in biases]
        stats.append({
            "core": idx,
            "pct": [round(p, 1) for p in pcts],
            "ideal": round(ideal, 1),
            "min": round(min_p, 1),
            "max": round(max_p, 1),
            "imbalance": round(max_p / max(ideal, 1e-6), 2),
            "entropy": round(h_norm, 3),
            "dead": sum(1 for p in pcts if p < 0.5),
            "bias": [round(b, 3) for b in b_floats],
            "bias_min": round(min(b_floats) if b_floats else 0.0, 3),
            "bias_max": round(max(b_floats) if b_floats else 0.0, 3),
        })
    return stats


def _format_moe_lines(stats_list: list) -> list:
    lines = []
    single = len(stats_list) == 1
    for s in stats_list:
        tag = "  MoE Load :" if single else f"  MoE C{s['core']:<2d}  :"
        lines.append(
            f"{tag} {s['pct']}% (ideal={s['ideal']:.1f}% | min-max={s['min']:.1f}-{s['max']:.1f}% | "
            f"max/id={s['imbalance']:.2f}x | H={s['entropy']:.3f} | dead={s['dead']} | "
            f"bias=[{s['bias_min']:+.3f}..{s['bias_max']:+.3f}])"
        )
    return lines


def _append_metrics_jsonl(save_dir: Optional[str], record: dict) -> None:
    if not save_dir:
        return
    os.makedirs(save_dir, exist_ok=True)
    m_path = os.path.join(save_dir, "metrics.jsonl")
    with open(m_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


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
            eos_id=tcfg.eos_id,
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

    resume_path = _resolve_resume_path(tcfg, "pt")
    ckpt_save_dir = tcfg.save_dir
    if ckpt_save_dir is None and tcfg.save_every > 0:
        ckpt_save_dir = os.path.dirname(os.path.abspath(tcfg.ckpt)) if tcfg.ckpt else "checkpoints"

    params_before = sum(p.numel() for p in model.parameters())
    mb_before = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    is_folded = bool(is_v2 and (not cfg.use_foldable_ffn))
    fold_step = None
    fold_err = 0.0
    start_step = 0
    last_val_loss = None
    resumed_ck = None

    if resume_path is not None:
        resumed_ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        if resumed_ck.get("folded", False) and not is_folded:
            model.set_fold_anneal(0.0)
            model.fold_all()
            is_folded = True
        model.load_state_dict(resumed_ck["model"], strict=True)
        model = model.to(device=device, dtype=torch.bfloat16)
        if "moe_last_load" in resumed_ck and resumed_ck["moe_last_load"] is not None:
            cores_list = model.cores if is_v2 else [model.core]
            for c_blk, ld in zip(cores_list, resumed_ck["moe_last_load"]):
                c_blk.moe.last_expert_load.copy_(torch.as_tensor(ld, dtype=torch.float32, device=device))
        start_step = int(resumed_ck.get("step", 0))
        fold_step = resumed_ck.get("fold_step", None)
        fold_err = float(resumed_ck.get("fold_err", 0.0))
        last_val_loss = resumed_ck.get("val_loss", None)

    muon_params, adam_params = split_muon_adam_params(model)
    n_muon = sum(p.numel() for p in muon_params)
    n_adam = sum(p.numel() for p in adam_params)
    params_after = sum(p.numel() for p in model.parameters())
    mb_after = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)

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
        eos_tag = f", DocFlush(eos={cfg.eos_id})" if getattr(cfg, "eos_id", None) is not None else ""
        print(f"Model        : TAI-SLM v2 (H-Net ratios={cfg.target_ratios}, M_cap={caps}, {seq_len}B ctx, T={cfg.num_loops} Loop, {conv_tag}ShortConv+SWA-{cfg.swa_window}, {gqa_tag}{qk_tag}{depth_tag}, {cfg.num_experts}E Top-{cfg.top_k}, {mtp_tag}{cmtp_hdr}, {norm_tag}, {ffn_tag}{ckpt_tag}{eos_tag})")
    else:
        print(f"Model        : TAI-SLM v1.1 ({tcfg.patch_size}B BLT, {seq_len}B ctx, T={cfg.num_loops} Loop, 2xShortConv+SWA, {cfg.num_experts}E Top-{cfg.top_k}, Byte-MTP)")
    print(f"Eğitim Param : {params_after / 1e6:.2f}M (Muon: {n_muon/1e6:.2f}M @ 4B/p | AdamW: {n_adam/1e6:.2f}M @ 8B/p) | BF16: {mb_after:.2f} MB")
    if not use_cuda_graph:
        cg_str = "OFF (Eager)"
    elif is_v2 and (not cfg.use_foldable_ffn):
        cg_str = "ON (Tek-Faz: Baştan 2L [F])"
    else:
        cg_str = "ON (2-Faz: [3L] + Katlanmış [F])"
    ga_str = f" | GA: {grad_accum} (Eff: {batch_size * seq_len * grad_accum // 1024}KB/step)" if grad_accum > 1 else ""
    fp8_str = f" | FP8: {fp8_mode}" if fp8_mode != "off" else ""
    ckpt_str = f" | SaveEvery: {tcfg.save_every} ({ckpt_save_dir})" if (ckpt_save_dir and tcfg.save_every > 0) else (f" | SaveDir: {ckpt_save_dir}" if ckpt_save_dir else "")
    res_str = f" | Resume: {resume_path} (step {start_step})" if resume_path else ""
    print(f"Optimizer    : BF16SRMuonHybrid (SR=ON) | CUDA Graph: {cg_str}{fp8_str}{ga_str}{ckpt_str}{res_str} | Steps: {max_steps}")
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
    if resumed_ck is not None:
        if resumed_ck.get("optimizer") is not None:
            opt.load_state_dict(resumed_ck["optimizer"])
        rng_ck = resumed_ck.get("rng")
        if isinstance(rng_ck, dict):
            if rng_ck.get("torch") is not None:
                torch.set_rng_state(rng_ck["torch"].cpu())
            if device.type == "cuda" and rng_ck.get("cuda") is not None:
                torch.cuda.set_rng_state(rng_ck["cuda"].cpu(), device)
            if rng_ck.get("numpy") is not None:
                np.random.set_state(rng_ck["numpy"])
        if resumed_ck.get("data_state") and hasattr(tr_src, "load_state_dict"):
            tr_src.load_state_dict(resumed_ck["data_state"])
        resumed_ck = None

    def _extract_torch_moe_stats():
        cores = model.cores if is_v2 else [model.core]
        loads = [c.moe.last_expert_load.detach().float().cpu().tolist() for c in cores]
        biases = [c.moe.expert_bias.detach().float().cpu().tolist() for c in cores]
        return _compute_moe_stats(loads, biases, cfg.top_k, cfg.num_experts)

    def _save_torch_state(path: str, cur_step: int, cur_val_loss=None) -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()
        cores = model.cores if is_v2 else [model.core]
        rng_state = {
            "torch": torch.get_rng_state().cpu(),
            "cuda": torch.cuda.get_rng_state(device).cpu() if device.type == "cuda" else None,
            "numpy": np.random.get_state(),
        }
        payload = {
            "arch": tcfg.model,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "step": int(cur_step),
            "folded": bool(is_folded),
            "fold_step": fold_step,
            "fold_err": float(fold_err),
            "moe_last_load": [c.moe.last_expert_load.detach().float().cpu() for c in cores],
            "rng": rng_state,
            "data_state": tr_src.state_dict() if hasattr(tr_src, "state_dict") else {},
            "dataset": tcfg.data,
            "config": cfg.to_dict(),
            "val_loss": float(cur_val_loss) if cur_val_loss is not None else None,
        }
        _atomic_torch_save(payload, path)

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
    log_every = int(tcfg.log_every) if int(tcfg.log_every) > 0 else max(1, max_steps // 6)

    graph = None
    graph_micro = None
    graph_opt = None
    graph_stream = torch.cuda.Stream() if use_cuda_graph else None
    eager_steps_left = 3 if use_cuda_graph else 0
    train_time = 0.0
    timed_steps = 0
    interval_active = False
    interval_t0 = 0.0
    last_completed_step = start_step

    if start_step >= max_steps:
        print(f">>> Resume: Checkpoint zaten step={start_step}/{max_steps} konumunda; yeni eğitim adımı çalıştırılmıyor.", flush=True)
    else:
        prefetcher = TorchBatchFeeder(tr_src, batch_size, seq_len, device=device)
        try:
            for step in range(start_step + 1, max_steps + 1):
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

                if step > start_step + 4 and not interval_active:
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

                last_completed_step = step
                if step > start_step + 4:
                    timed_steps += 1

                if step % log_every == 0 or step == start_step + 1 or step == max_steps:
                    if interval_active:
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        train_time += time.perf_counter() - interval_t0
                        interval_active = False
                    elif device.type == "cuda":
                        torch.cuda.synchronize()

                    bps = (timed_steps * bytes_per_step) / train_time if train_time > 0 else 0.0
                    val_loss, val_bpb, val_ppl, ldiff = evaluate(tcfg.eval_iters)
                    last_val_loss = val_loss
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
                    tr_l = float(static_main_loss.item())
                    print(
                        f"Step {step:4d}/{max_steps} [{fold_tag}] | a={alpha:.2f} | TrLoss: {tr_l:.4f} | "
                        f"ValLoss: {val_loss:.4f} (BPB {val_bpb:.2f}, PPL {val_ppl:5.2f}){chunk_log} | "
                        f"LoopDiff: {ldiff:.3f} | {speed_str} | VRAM: {peak_mb:4.0f}MB",
                        flush=True,
                    )
                    moe_stats = _extract_torch_moe_stats()
                    for m_line in _format_moe_lines(moe_stats):
                        print(m_line, flush=True)
                    _append_metrics_jsonl(
                        tcfg.save_dir,
                        {
                            "step": step,
                            "tr_loss": round(tr_l, 5),
                            "val_loss": round(val_loss, 5),
                            "val_bpb": round(val_bpb, 5),
                            "val_ppl": round(val_ppl, 4),
                            "bps": round(bps, 1),
                            "loop_diff": round(ldiff, 4),
                            "vram_mb": round(peak_mb, 1),
                            "moe": moe_stats,
                        },
                    )

                if ckpt_save_dir is not None and tcfg.save_every > 0 and step % tcfg.save_every == 0 and step < max_steps:
                    if interval_active:
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        train_time += time.perf_counter() - interval_t0
                        interval_active = False
                    step_ckpt_path = os.path.join(ckpt_save_dir, f"step_{step:07d}.pt")
                    latest_ckpt_path = os.path.join(ckpt_save_dir, "latest.pt")
                    _save_torch_state(step_ckpt_path, step, cur_val_loss=last_val_loss)
                    _copy_atomic(step_ckpt_path, latest_ckpt_path)
                    _rotate_step_checkpoints(ckpt_save_dir, "pt", tcfg.keep_last)
                    print(f">>> Step {step}: Checkpoint kaydedildi -> {step_ckpt_path} (latest güncel)", flush=True)
        except KeyboardInterrupt:
            if ckpt_save_dir is not None and last_completed_step > start_step:
                emerg_path = os.path.join(ckpt_save_dir, "latest.pt")
                _save_torch_state(emerg_path, last_completed_step, cur_val_loss=last_val_loss)
                print(f"\n>>> Kesinti: acil checkpoint kaydedildi -> {emerg_path} (step={last_completed_step})", flush=True)
            raise
        finally:
            prefetcher.close()

    if start_step < max_steps and not is_folded:
        model.eval()
        xb_chk, _ = sample_torch_batch(va_src, min(8, batch_size), seq_len, device=device)
        with torch.no_grad():
            logits_before, _, _, _ = model(xb_chk, targets=None, use_mtp=False)
        model.fold_all()
        with torch.no_grad():
            logits_after, _, _, _ = model(xb_chk, targets=None, use_mtp=False)
            fold_err = (logits_before.float() - logits_after.float()).abs().max().item()
        is_folded = True
        params_after = sum(p.numel() for p in model.parameters())
        mb_after = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)

    val_loss, val_bpb, val_ppl, ldiff = evaluate(max(tcfg.eval_iters, 30))
    print("-" * 98)
    fold_info = "Yok (Baştan 2L)" if (is_v2 and not cfg.use_foldable_ffn) else (f"Step {fold_step}" if fold_step is not None else "Eğitim Sonu")
    print(f"FİNAL ÖZET (Katlama: {fold_info}, Fold Max Err BF16: {fold_err:.4f})")
    print(f"Parametreler : {params_before/1e6:.2f}M ({mb_before:.2f} MB)  -->  {params_after/1e6:.2f}M ({mb_after:.2f} MB)  [-{(1 - params_after/params_before)*100:.1f}%]")
    print(f"Katlanmış Final Val: Loss={val_loss:.4f} | BPB={val_bpb:.2f} | PPL={val_ppl:.2f} | Tur1-Tur2 Farkı={ldiff:.3f}")
    steady_bps = (timed_steps * bytes_per_step) / train_time if train_time > 0 else 0.0
    steady_start = start_step + 5
    print(f"Saf Eğitim Hızı (Step {steady_start}..{max_steps}): {steady_bps/1000:.1f}k B/s ({train_time:.2f}s / {timed_steps} step)")
    for m_line in _format_moe_lines(_extract_torch_moe_stats()):
        print(m_line)
    print(f"MoE Dynamic Bias: {[round(b, 3) for b in model.core.moe.expert_bias.tolist()]}")
    load_pct = [round(v / float(cfg.top_k) * 100.0, 1) for v in model.core.moe.last_expert_load.tolist()]
    print(f"MoE Uzman Yükü  : {load_pct}  (İdeal = %{100.0/cfg.num_experts:.1f} her uzman)")

    if tcfg.ckpt is not None:
        ckpt_path = tcfg.ckpt
    elif tcfg.save_dir is not None:
        ckpt_path = os.path.join(tcfg.save_dir, "final.pt")
    elif is_v2:
        cmtp_suf = "" if cfg.chunk_mtp_weight > 0.0 else "_nocmtp"
        ckpt_path = f"tai_slm_v2_bf16_folded{cmtp_suf}.pt" if seq_len == 512 else f"tai_slm_v2_bf16_folded_{seq_len}b{cmtp_suf}.pt"
    else:
        ckpt_path = "tai_slm_bf16_folded.pt" if tcfg.patch_size == 16 else f"tai_slm_bf16_folded_p{tcfg.patch_size}.pt"
    if start_step < max_steps or not os.path.isfile(ckpt_path):
        _save_torch_state(ckpt_path, last_completed_step, cur_val_loss=val_loss)
    if ckpt_save_dir is not None and start_step < max_steps:
        latest_ckpt_path = os.path.join(ckpt_save_dir, "latest.pt")
        if os.path.abspath(ckpt_path) != os.path.abspath(latest_ckpt_path):
            _copy_atomic(ckpt_path, latest_ckpt_path)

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
        make_fsdp_sharding_mask,
        _coerce_cfg,
    )
    from .ckpt_convert import save_jax_checkpoint, load_jax_checkpoint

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

    def _serialize_jax_key(k) -> dict:
        is_typed = not jnp.issubdtype(k.dtype, jnp.unsignedinteger)
        raw = jax.random.key_data(k) if is_typed else k
        return {
            "data": [int(x) for x in np.asarray(jax.device_get(raw), dtype=np.uint32).ravel().tolist()],
            "typed": bool(is_typed),
        }

    def _deserialize_jax_key(meta_k, fallback_seed: int):
        if isinstance(meta_k, dict) and meta_k.get("data"):
            u32 = jnp.asarray(meta_k["data"], dtype=jnp.uint32)
            return jax.random.wrap_key_data(u32) if meta_k.get("typed", False) else u32
        if isinstance(meta_k, (list, tuple)) and meta_k:
            return jnp.asarray(meta_k, dtype=jnp.uint32)
        return jax.random.PRNGKey(fallback_seed)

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
            eos_id=tcfg.eos_id,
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

    resume_path = _resolve_resume_path(tcfg, "npz")
    ckpt_save_dir = tcfg.save_dir
    if ckpt_save_dir is None and tcfg.save_every > 0:
        ckpt_save_dir = os.path.dirname(os.path.abspath(tcfg.ckpt)) if tcfg.ckpt else "checkpoints"

    key = jax.random.PRNGKey(tcfg.seed)
    key, init_key = jax.random.split(key)
    start_step = 0
    fold_step = None
    fold_err = 0.0
    last_val_loss = None

    if resume_path is not None:
        jckpt = load_jax_checkpoint(resume_path)
        cfg = _coerce_cfg(tcfg.model, jckpt["config"])
        params = jax.device_put(jckpt["params"])
        state = jax.device_put(jckpt["state"])
        opt_state = jax.device_put(jckpt["opt_state"]) if jckpt.get("opt_state") is not None else init_muon_hybrid_state(params)
        ts = jckpt.get("train_state") or {}
        start_step = int(ts.get("step", int(jax.device_get(opt_state["step"]))))
        is_folded = bool(jckpt.get("folded", False)) or bool(is_v2 and not cfg.use_foldable_ffn)
        fold_step = ts.get("fold_step", None)
        fold_err = float(ts.get("fold_err", 0.0))
        last_val_loss = ts.get("val_loss", None)
        key = _deserialize_jax_key(ts.get("jax_key"), tcfg.seed)
        if ts.get("data_state") and hasattr(tr_src, "load_state_dict"):
            tr_src.load_state_dict(ts["data_state"])
    else:
        (params, state), cfg = init_jax_model(tcfg.model, cfg_in, init_key, dtype=jnp.bfloat16)
        opt_state = init_muon_hybrid_state(params)
        is_folded = bool(is_v2 and (not cfg.use_foldable_ffn))

    devs = jax.devices()
    n_avail = len(devs)
    req_devs = int(tcfg.jax_devices)
    if req_devs > 0:
        if req_devs > n_avail:
            raise ValueError(
                f"jax_devices={req_devs} istendi ama yalnızca {n_avail} JAX cihazı mevcut ({devs})."
            )
        if batch_size % req_devs != 0:
            near_b = ((batch_size + req_devs - 1) // req_devs) * req_devs
            raise ValueError(
                f"batch_size ({batch_size}), jax_devices ({req_devs}) değerine tam bölünmelidir "
                f"(öneri: --batch-size {near_b})."
            )
        dp_n = req_devs
    else:
        dp_n = math.gcd(batch_size, n_avail) if n_avail > 1 else 1
        if n_avail > 1 and dp_n < n_avail:
            near_b = ((batch_size + n_avail - 1) // n_avail) * n_avail
            print(
                f">>> UYARI: {n_avail} JAX cihazı mevcut ({devs[0].platform.upper()}) ancak batch_size={batch_size} "
                f"{n_avail}'e bölünmediği için yalnızca {dp_n}/{n_avail} cihaz kullanılıyor "
                f"(tüm cihazlar için --batch-size {near_b} önerilir).",
                flush=True,
            )

    req_sharding = str(tcfg.jax_sharding).lower().strip()
    if req_sharding not in ("auto", "dp", "fsdp"):
        raise ValueError(f"Geçersiz jax_sharding: {tcfg.jax_sharding!r} ('auto', 'dp', 'fsdp' olmalı)")

    params_before = count_params_jax(params)
    mb_before = _model_bytes_mb(params)
    params_after = params_before
    mb_after = mb_before
    n_muon, n_adam = _walk_count_muon_adam(params)

    if dp_n == 1:
        sharding_mode = "single"
    elif req_sharding == "auto":
        sharding_mode = "fsdp" if params_before >= 100_000_000 else "dp"
    else:
        sharding_mode = req_sharding
    use_fsdp = sharding_mode == "fsdp"

    active_devs = devs[:dp_n]
    mesh = None
    rep_sharding = None
    dp_batch_sharding = None
    dp_feeder_sharding = None
    _shard_map = None
    _smap_kw = {}
    if dp_n > 1:
        import inspect
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

        _shard_map = getattr(jax, "shard_map", None)
        if _shard_map is None:
            from jax.experimental.shard_map import shard_map as _shard_map
        _smap_params = inspect.signature(_shard_map).parameters
        _smap_kw = (
            {"check_vma": False}
            if "check_vma" in _smap_params
            else ({"check_rep": False} if "check_rep" in _smap_params else {})
        )
        mesh = Mesh(np.array(active_devs), ("dp",))
        rep_sharding = NamedSharding(mesh, P())
        dp_batch_sharding = NamedSharding(mesh, P("dp", None))
        dp_feeder_sharding = NamedSharding(mesh, P(None, "dp", None)) if grad_accum > 1 else dp_batch_sharding

    def _build_fsdp_layout(cur_p, cur_o):
        f_mask = make_fsdp_sharding_mask(cur_p, dp_n)

        def _leaf_spec(a):
            return P("dp", *([None] * (a.ndim - 1))) if (a.ndim >= 2 and a.shape[0] % dp_n == 0) else P()

        p_specs = jax.tree_util.tree_map(_leaf_spec, cur_p)
        o_specs = jax.tree_util.tree_map(_leaf_spec, cur_o)
        p_sh = jax.tree_util.tree_map(lambda sp: NamedSharding(mesh, sp), p_specs)
        o_sh = jax.tree_util.tree_map(lambda sp: NamedSharding(mesh, sp), o_specs)
        return f_mask, p_specs, o_specs, p_sh, o_sh

    fsdp_mask = None
    param_specs = None
    opt_specs = None
    sharded_pct = 0.0
    if use_fsdp:
        fsdp_mask, param_specs, opt_specs, param_shardings, opt_shardings = _build_fsdp_layout(params, opt_state)
        sh_el = sum(
            int(a.size) for a, m in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(fsdp_mask)) if m
        )
        sharded_pct = (100.0 * sh_el / max(1, params_before))
        params = jax.tree_util.tree_map(jax.device_put, params, param_shardings)
        opt_state = jax.tree_util.tree_map(jax.device_put, opt_state, opt_shardings)
        state = jax.device_put(state, rep_sharding)
    elif dp_n > 1:
        params, state, opt_state = jax.device_put((params, state, opt_state), rep_sharding)

    if use_fsdp:
        dp_hdr = f", DP={dp_n}x FSDP/ZeRO-3 (local B={batch_size // dp_n}, {sharded_pct:.1f}% sharded)"
    elif dp_n > 1:
        dp_hdr = f", DP={dp_n}x shard_map (local B={batch_size // dp_n})"
    else:
        dp_hdr = ""
    print(f"Backend      : JAX/XLA ({devs[0]}, {devs[0].platform.upper()}, adet={n_avail}{dp_hdr})")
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
        eos_tag = f", DocFlush(eos={cfg.eos_id})" if getattr(cfg, "eos_id", None) is not None else ""
        print(f"Model        : TAI-SLM v2 JAX (H-Net ratios={cfg.target_ratios}, M_cap={caps}, seq={seq_len}, T={cfg.num_loops} Loop, {conv_tag}ShortConv+SWA-{cfg.swa_window}, {gqa_tag}{qk_tag}{depth_tag}, {cfg.num_experts}E Top-{cfg.top_k}, {mtp_tag}{cmtp_hdr}, {norm_tag}, {ffn_tag}{ckpt_tag}{eos_tag})")
    else:
        print(f"Model        : TAI-SLM v1.1 JAX ({cfg.patch_size}B BLT, seq={seq_len}, T={cfg.num_loops} Loop, {cfg.num_experts}E Top-{cfg.top_k})")
    print(f"Eğitim Param : {params_before/1e6:.2f}M (Muon: {n_muon/1e6:.2f}M @ 4B/p | AdamW: {n_adam/1e6:.2f}M @ 8B/p) | BF16: {mb_before:.2f} MB")
    fp8_mode = detect_jax_fp8_mode(tcfg.fp8)
    use_fp8 = fp8_mode != "off"
    jit_phase = "Tek-Fazlı @jax.jit (Baştan 2L [F])" if (is_v2 and not cfg.use_foldable_ffn) else "2-Fazlı @jax.jit"
    ga_str = f" | GA: {grad_accum} (Eff: {batch_size * seq_len * grad_accum // 1024}KB/step)" if grad_accum > 1 else ""
    fp8_str = f" | FP8: {fp8_mode}" if use_fp8 else ""
    ckpt_str = f" | SaveEvery: {tcfg.save_every} ({ckpt_save_dir})" if (ckpt_save_dir and tcfg.save_every > 0) else (f" | SaveDir: {ckpt_save_dir}" if ckpt_save_dir else "")
    res_str = f" | Resume: {resume_path} (step {start_step})" if resume_path else ""
    print(f"Optimizer    : JAX BF16SRMuonHybrid (SR=ON) | {jit_phase}{fp8_str}{ga_str}{ckpt_str}{res_str} | Steps: {max_steps}")
    print("-" * 98, flush=True)

    def _compute_local_grads(pr, st, x_in, y_in, al, fsdp_axis=None, cur_fsdp_mask=None):
        def _micro_loss(p_cur, x_m, y_m):
            _, total_loss, main_loss, aux = apply_jax_model(
                tcfg.model, p_cur, st, cfg, x_m, targets=y_m, alpha=al,
                use_mtp=True, return_loop_probs=True, return_logits=(not is_v2),
                fp8_train=use_fp8, fsdp_axis=fsdp_axis, fsdp_mask=cur_fsdp_mask,
            )
            return total_loss, (main_loss, aux)

        n_cores = cfg.num_core_layers if is_v2 else 1
        if grad_accum == 1:
            (_, (main_loss, aux)), grads = jax.value_and_grad(_micro_loss, has_aux=True)(pr, x_in, y_in)
            return grads, main_loss, aux

        init_grads = jax.tree_util.tree_map(jnp.zeros_like, pr)
        init_ml = jnp.asarray(0.0, dtype=jnp.float32)
        init_load = jnp.zeros((cfg.num_experts,), dtype=jnp.float32)
        init_all_loads = jnp.zeros((n_cores, cfg.num_experts), dtype=jnp.float32)

        def _accum_body(carry, micro_xy):
            g_acc, ml_acc, load_acc, all_loads_acc = carry
            xm, ym = micro_xy
            (_, (ml, aux_m)), gm = jax.value_and_grad(_micro_loss, has_aux=True)(pr, xm, ym)
            g_acc = jax.tree_util.tree_map(lambda a, b: a + b, g_acc, gm)
            m_all_loads = aux_m.get("all_expert_loads", aux_m["avg_expert_load"][None, :])
            return (
                g_acc,
                ml_acc + ml,
                load_acc + aux_m["avg_expert_load"],
                all_loads_acc + m_all_loads,
            ), aux_m

        (grads_sum, ml_sum, load_sum, all_loads_sum), aux_all = jax.lax.scan(
            _accum_body, (init_grads, init_ml, init_load, init_all_loads), (x_in, y_in)
        )
        inv_ga = jnp.asarray(1.0 / float(grad_accum), dtype=jnp.float32)
        grads = jax.tree_util.tree_map(lambda g: (g.astype(jnp.float32) * inv_ga).astype(g.dtype), grads_sum)
        main_loss = ml_sum * inv_ga
        aux = jax.tree_util.tree_map(lambda a: a[-1], aux_all)
        aux["avg_expert_load"] = load_sum * inv_ga
        aux["all_expert_loads"] = all_loads_sum * inv_ga
        return grads, main_loss, aux

    def _build_step_fns(cur_fmask, cur_pspecs, cur_ospecs):
        if use_fsdp:
            in_xy_spec = P(None, "dp", None) if grad_accum > 1 else P("dp", None)

            @jax.jit(donate_argnums=(0, 1, 2))
            def _jit_train(p, s, o, xb, yb, alpha, lr_scale, bias_lr, step_key):
                def _fsdp_step(pl, sl, ol, xbl, ybl, al, lrs, blr, sk):
                    g_loc, ml_loc, aux_loc = _compute_local_grads(
                        pl, sl, xbl, ybl, al, fsdp_axis="dp", cur_fsdp_mask=cur_fmask
                    )
                    inv_dp = jnp.asarray(1.0 / float(dp_n), dtype=jnp.float32)
                    g_mean = jax.tree_util.tree_map(
                        lambda g, sh: (g.astype(jnp.float32) * inv_dp).astype(g.dtype) if sh else jax.lax.pmean(g, "dp"),
                        g_loc,
                        cur_fmask,
                    )
                    ml_mean = jax.lax.pmean(ml_loc, "dp")
                    aux_mean = jax.tree_util.tree_map(lambda a: jax.lax.pmean(a, "dp"), aux_loc)
                    new_p, new_o = muon_hybrid_step(
                        pl, g_mean, ol, lr_scale=lrs, key=sk,
                        lr=tcfg.muon_lr, momentum=0.95, adam_lr=tcfg.max_lr, adam_betas=(0.9, 0.95),
                        weight_decay=tcfg.weight_decay, use_sr=True, grad_clip=1.0,
                        fsdp_axis="dp", fsdp_mask=cur_fmask, dp_n=dp_n,
                    )
                    new_s = update_moe_biases_jax(
                        tcfg.model,
                        sl,
                        aux_mean["avg_expert_load"],
                        cfg,
                        bias_lr=blr,
                        all_loads=aux_mean.get("all_expert_loads"),
                    )
                    return new_p, new_s, new_o, ml_mean, aux_mean

                return _shard_map(
                    _fsdp_step,
                    mesh=mesh,
                    in_specs=(cur_pspecs, P(), cur_ospecs, in_xy_spec, in_xy_spec, P(), P(), P(), P()),
                    out_specs=(cur_pspecs, P(), cur_ospecs, P(), P()),
                    **_smap_kw,
                )(p, s, o, xb, yb, alpha, lr_scale, bias_lr, step_key)

            @jax.jit
            def _jit_eval(p, s, xb, yb, alpha):
                def _fsdp_eval(pl, sl, xbl, ybl, al):
                    _, _, ml_loc, aux_loc = apply_jax_model(
                        tcfg.model, pl, sl, cfg, xbl, targets=ybl, alpha=al,
                        use_mtp=False, return_loop_probs=True, return_logits=(not is_v2),
                        fsdp_axis="dp", fsdp_mask=cur_fmask,
                    )
                    return (
                        jax.lax.pmean(ml_loc, "dp"),
                        jax.tree_util.tree_map(lambda a: jax.lax.pmean(a, "dp"), aux_loc["loop_probs"]),
                    )

                return _shard_map(
                    _fsdp_eval,
                    mesh=mesh,
                    in_specs=(cur_pspecs, P(), P("dp", None), P("dp", None), P()),
                    out_specs=(P(), P()),
                    **_smap_kw,
                )(p, s, xb, yb, alpha)

            @jax.jit
            def _jit_logits(p, s, xb, alpha):
                def _fsdp_logits(pl, sl, xbl, al):
                    logits, _, _, _ = apply_jax_model(
                        tcfg.model, pl, sl, cfg, xbl, targets=None, alpha=al,
                        use_mtp=False, return_loop_probs=False,
                        fsdp_axis="dp", fsdp_mask=cur_fmask,
                    )
                    return logits

                return _shard_map(
                    _fsdp_logits,
                    mesh=mesh,
                    in_specs=(cur_pspecs, P(), P("dp", None), P()),
                    out_specs=P("dp", None, None),
                    **_smap_kw,
                )(p, s, xb, alpha)

            return _jit_train, _jit_eval, _jit_logits

        @jax.jit(donate_argnums=(0, 1, 2))
        def _jit_train(p, s, o, xb, yb, alpha, lr_scale, bias_lr, step_key):
            if dp_n > 1:
                def _dp_grad(pl, sl, xbl, ybl, al):
                    g_loc, ml_loc, aux_loc = _compute_local_grads(pl, sl, xbl, ybl, al)
                    return (
                        jax.lax.pmean(g_loc, "dp"),
                        jax.lax.pmean(ml_loc, "dp"),
                        jax.tree_util.tree_map(lambda a: jax.lax.pmean(a, "dp"), aux_loc),
                    )

                in_xy_spec = P(None, "dp", None) if grad_accum > 1 else P("dp", None)
                grads, main_loss, aux = _shard_map(
                    _dp_grad,
                    mesh=mesh,
                    in_specs=(P(), P(), in_xy_spec, in_xy_spec, P()),
                    out_specs=(P(), P(), P()),
                    **_smap_kw,
                )(p, s, xb, yb, alpha)
            else:
                grads, main_loss, aux = _compute_local_grads(p, s, xb, yb, alpha)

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

        if dp_n > 1:
            @jax.jit
            def _jit_eval(p, s, xb, yb, alpha):
                def _dp_eval(pl, sl, xbl, ybl, al):
                    _, _, ml_loc, aux_loc = apply_jax_model(
                        tcfg.model, pl, sl, cfg, xbl, targets=ybl, alpha=al,
                        use_mtp=False, return_loop_probs=True, return_logits=(not is_v2),
                    )
                    return (
                        jax.lax.pmean(ml_loc, "dp"),
                        jax.tree_util.tree_map(lambda a: jax.lax.pmean(a, "dp"), aux_loc["loop_probs"]),
                    )

                return _shard_map(
                    _dp_eval,
                    mesh=mesh,
                    in_specs=(P(), P(), P("dp", None), P("dp", None), P()),
                    out_specs=(P(), P()),
                    **_smap_kw,
                )(p, s, xb, yb, alpha)

            @jax.jit
            def _jit_logits(p, s, xb, alpha):
                def _dp_logits(pl, sl, xbl, al):
                    logits, _, _, _ = apply_jax_model(
                        tcfg.model, pl, sl, cfg, xbl, targets=None, alpha=al, use_mtp=False, return_loop_probs=False
                    )
                    return logits

                return _shard_map(
                    _dp_logits,
                    mesh=mesh,
                    in_specs=(P(), P(), P("dp", None), P()),
                    out_specs=P("dp", None, None),
                    **_smap_kw,
                )(p, s, xb, alpha)
        else:
            @jax.jit
            def _jit_eval(p, s, xb, yb, alpha):
                _, _, main_loss, aux = apply_jax_model(
                    tcfg.model, p, s, cfg, xb, targets=yb, alpha=alpha,
                    use_mtp=False, return_loop_probs=True, return_logits=(not is_v2),
                )
                return main_loss, aux["loop_probs"]

            @jax.jit
            def _jit_logits(p, s, xb, alpha):
                logits, _, _, _ = apply_jax_model(
                    tcfg.model, p, s, cfg, xb, targets=None, alpha=alpha, use_mtp=False, return_loop_probs=False
                )
                return logits

        return _jit_train, _jit_eval, _jit_logits

    jit_train_step, jit_eval_step, jit_logits = _build_step_fns(fsdp_mask, param_specs, opt_specs)

    def evaluate(p, s, cur_alpha: float, eval_iters: int):
        losses, ldiffs = [], []
        alpha_arr = jnp.asarray(cur_alpha, dtype=jnp.float32)
        if dp_n > 1:
            alpha_arr = jax.device_put(alpha_arr, rep_sharding)
        for _ in range(eval_iters):
            xb_e, yb_e = sample_jax_batch(va_src, batch_size, seq_len, sharding=dp_batch_sharding)
            ml, lp = jit_eval_step(p, s, xb_e, yb_e, alpha_arr)
            losses.append(float(jax.device_get(ml)))
            if len(lp) >= 2:
                lp0 = np.asarray(jax.device_get(lp[0]))
                lp1 = np.asarray(jax.device_get(lp[1]))
                ldiffs.append(float(np.sum(np.abs(lp0 - lp1)) / 2.0))
        mean_loss = sum(losses) / len(losses)
        return mean_loss, mean_loss / math.log(2.0), math.exp(min(mean_loss, 20.0)), (sum(ldiffs) / len(ldiffs) if ldiffs else 0.0)

    def _extract_jax_moe_stats(s_dict):
        if is_v2:
            cores_s = [s_dict["backbone"]["core"]["moe"]]
            if "extra_cores" in s_dict["backbone"]:
                ex = s_dict["backbone"]["extra_cores"]
                cores_s.extend(ex[str(i)]["moe"] for i in range(len(ex)))
        else:
            cores_s = [s_dict["core"]["moe"]]
        loads = [np.asarray(jax.device_get(m["last_expert_load"])).tolist() for m in cores_s]
        biases = [np.asarray(jax.device_get(m["expert_bias"])).tolist() for m in cores_s]
        return _compute_moe_stats(loads, biases, cfg.top_k, cfg.num_experts)

    def _save_jax_state(path: str, cur_step: int, cur_val_loss=None) -> None:
        jax.block_until_ready((params, state, opt_state))
        t_state = {
            "step": int(cur_step),
            "fold_step": fold_step,
            "fold_err": float(fold_err),
            "jax_key": _serialize_jax_key(key),
            "data_state": tr_src.state_dict() if hasattr(tr_src, "state_dict") else {},
            "val_loss": float(cur_val_loss) if cur_val_loss is not None else None,
        }
        save_jax_checkpoint(
            path,
            arch=tcfg.model,
            cfg=cfg,
            params=params,
            state=state,
            folded=bool(is_folded),
            dataset=tcfg.data,
            opt_state=opt_state,
            train_state=t_state,
        )

    bytes_per_step = batch_size * seq_len * grad_accum
    warmup_steps = min(60, max(1, max_steps // 10))
    log_every = int(tcfg.log_every) if int(tcfg.log_every) > 0 else max(1, max_steps // 6)

    train_time = 0.0
    timed_steps = 0
    interval_active = False
    interval_t0 = 0.0
    last_completed_step = start_step

    if start_step >= max_steps:
        print(f">>> Resume: Checkpoint zaten step={start_step}/{max_steps} konumunda; yeni eğitim adımı çalıştırılmıyor.", flush=True)
    else:
        prefetcher = JaxBatchFeeder(tr_src, batch_size, seq_len, grad_accum=grad_accum, sharding=dp_feeder_sharding)
        try:
            for step in range(start_step + 1, max_steps + 1):
                alpha = _compute_alpha(step, max_steps, is_v2, getattr(cfg, "use_foldable_ffn", True))

                if alpha == 0.0 and not is_folded:
                    if interval_active:
                        jax.block_until_ready(params)
                        train_time += time.perf_counter() - interval_t0
                        interval_active = False

                    chk_b = dp_n if dp_n > 1 else min(4, batch_size)
                    x_chk, _ = sample_jax_batch(va_src, chk_b, seq_len, sharding=dp_batch_sharding)
                    zero_a = jnp.asarray(0.0, dtype=jnp.float32)
                    if dp_n > 1:
                        zero_a = jax.device_put(zero_a, rep_sharding)
                    log_before = jit_logits(params, state, x_chk, zero_a)
                    params, opt_state = fold_params_and_opt(params, opt_state)
                    if use_fsdp:
                        fsdp_mask, param_specs, opt_specs, param_shardings, opt_shardings = _build_fsdp_layout(params, opt_state)
                        params = jax.tree_util.tree_map(jax.device_put, params, param_shardings)
                        opt_state = jax.tree_util.tree_map(jax.device_put, opt_state, opt_shardings)
                        jit_train_step, jit_eval_step, jit_logits = _build_step_fns(fsdp_mask, param_specs, opt_specs)
                    elif dp_n > 1:
                        params, opt_state = jax.device_put((params, opt_state), rep_sharding)
                    log_after = jit_logits(params, state, x_chk, zero_a)
                    fold_err = float(
                        np.max(np.abs(
                            np.asarray(jax.device_get(log_before), dtype=np.float32)
                            - np.asarray(jax.device_get(log_after), dtype=np.float32)
                        ))
                    )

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

                if step > start_step + 2 and not interval_active:
                    interval_t0 = time.perf_counter()
                    interval_active = True

                alpha_j = jnp.asarray(alpha, dtype=jnp.float32)
                lr_j = jnp.asarray(lr_scale, dtype=jnp.float32)
                blr_j = jnp.asarray(bias_lr, dtype=jnp.float32)
                sk_in = step_key
                if dp_n > 1:
                    alpha_j, lr_j, blr_j, sk_in = jax.device_put((alpha_j, lr_j, blr_j, sk_in), rep_sharding)
                params, state, opt_state, main_loss, aux = jit_train_step(
                    params, state, opt_state, xb, yb, alpha_j, lr_j, blr_j, sk_in,
                )
                if step in (start_step + 1, fold_step):
                    jax.block_until_ready(main_loss)

                last_completed_step = step
                if step > start_step + 2:
                    timed_steps += 1

                if step % log_every == 0 or step == start_step + 1 or step == max_steps:
                    jax.block_until_ready(main_loss)
                    if interval_active:
                        train_time += time.perf_counter() - interval_t0
                        interval_active = False

                    last_main_loss = float(jax.device_get(main_loss))
                    last_stage_stats = aux["stage_stats"]
                    bps = (timed_steps * bytes_per_step) / train_time if train_time > 0 else 0.0
                    val_loss, val_bpb, val_ppl, ldiff = evaluate(params, state, alpha, tcfg.eval_iters)
                    last_val_loss = val_loss
                    fold_tag = "F" if is_folded else "3L"
                    speed_str = f"{bps/1000:5.1f}k B/s" if timed_steps > 0 else " compile "
                    chunk_log = ""
                    if is_v2 and len(last_stage_stats) > 0:
                        parts = []
                        for idx_s, (f_r, ov_r, _) in enumerate(last_stage_stats):
                            rate = max(float(jax.device_get(f_r)), 1e-6)
                            ovf = float(jax.device_get(ov_r)) * 100.0
                            prefix = f"S{idx_s+1}:" if len(last_stage_stats) > 1 else ""
                            parts.append(f"{prefix}{1.0/rate:.2f}B(Ovf {ovf:.1f}%)")
                        cmtp_log = f" | CMTP: {float(jax.device_get(aux['chunk_mtp_loss'])):.3f}" if cfg.chunk_mtp_weight > 0.0 else ""
                        chunk_log = f" | Chunk: {'/'.join(parts)}{cmtp_log}"
                    print(
                        f"Step {step:4d}/{max_steps} [{fold_tag}] | a={alpha:.2f} | TrLoss: {last_main_loss:.4f} | "
                        f"ValLoss: {val_loss:.4f} (BPB {val_bpb:.2f}, PPL {val_ppl:5.2f}){chunk_log} | "
                        f"LoopDiff: {ldiff:.3f} | {speed_str}",
                        flush=True,
                    )
                    moe_stats = _extract_jax_moe_stats(state)
                    for m_line in _format_moe_lines(moe_stats):
                        print(m_line, flush=True)
                    _append_metrics_jsonl(
                        tcfg.save_dir,
                        {
                            "step": step,
                            "tr_loss": round(last_main_loss, 5),
                            "val_loss": round(val_loss, 5),
                            "val_bpb": round(val_bpb, 5),
                            "val_ppl": round(val_ppl, 4),
                            "bps": round(bps, 1),
                            "loop_diff": round(ldiff, 4),
                            "moe": moe_stats,
                        },
                    )

                if ckpt_save_dir is not None and tcfg.save_every > 0 and step % tcfg.save_every == 0 and step < max_steps:
                    if interval_active:
                        jax.block_until_ready(params)
                        train_time += time.perf_counter() - interval_t0
                        interval_active = False
                    step_ckpt_path = os.path.join(ckpt_save_dir, f"step_{step:07d}.npz")
                    latest_ckpt_path = os.path.join(ckpt_save_dir, "latest.npz")
                    _save_jax_state(step_ckpt_path, step, cur_val_loss=last_val_loss)
                    _copy_atomic(step_ckpt_path, latest_ckpt_path)
                    _rotate_step_checkpoints(ckpt_save_dir, "npz", tcfg.keep_last)
                    print(f">>> Step {step}: Checkpoint kaydedildi -> {step_ckpt_path} (latest güncel)", flush=True)
        except KeyboardInterrupt:
            if ckpt_save_dir is not None and last_completed_step > start_step:
                emerg_path = os.path.join(ckpt_save_dir, "latest.npz")
                _save_jax_state(emerg_path, last_completed_step, cur_val_loss=last_val_loss)
                print(f"\n>>> Kesinti: acil checkpoint kaydedildi -> {emerg_path} (step={last_completed_step})", flush=True)
            raise
        finally:
            prefetcher.close()

    if start_step < max_steps and not is_folded:
        params, opt_state = fold_params_and_opt(params, opt_state)
        if use_fsdp:
            fsdp_mask, param_specs, opt_specs, param_shardings, opt_shardings = _build_fsdp_layout(params, opt_state)
            params = jax.tree_util.tree_map(jax.device_put, params, param_shardings)
            opt_state = jax.tree_util.tree_map(jax.device_put, opt_state, opt_shardings)
            jit_train_step, jit_eval_step, jit_logits = _build_step_fns(fsdp_mask, param_specs, opt_specs)
        elif dp_n > 1:
            params, opt_state = jax.device_put((params, opt_state), rep_sharding)
        is_folded = True
        params_after = count_params_jax(params)
        mb_after = _model_bytes_mb(params)

    val_loss, val_bpb, val_ppl, ldiff = evaluate(params, state, 0.0, tcfg.eval_iters)
    print("-" * 98)
    fold_info = "Yok (Baştan 2L)" if (is_v2 and not cfg.use_foldable_ffn) else (f"Step {fold_step}" if fold_step is not None else "Eğitim Sonu")
    print(f"FİNAL ÖZET (JAX Katlama: {fold_info}, Fold Max Err BF16: {fold_err:.4f})")
    print(f"Parametreler : {params_before/1e6:.2f}M ({mb_before:.2f} MB)  -->  {params_after/1e6:.2f}M ({mb_after:.2f} MB)  [-{(1 - params_after/params_before)*100:.1f}%]")
    print(f"Katlanmış Final Val: Loss={val_loss:.4f} | BPB={val_bpb:.2f} | PPL={val_ppl:.2f} | Tur1-Tur2 Farkı={ldiff:.3f}")
    steady_bps = (timed_steps * bytes_per_step) / train_time if train_time > 0 else 0.0
    steady_start = start_step + 3
    print(f"Saf Eğitim Hızı (Step {steady_start}..{max_steps}): {steady_bps/1000:.1f}k B/s ({train_time:.2f}s / {timed_steps} step)")

    for m_line in _format_moe_lines(_extract_jax_moe_stats(state)):
        print(m_line)
    moe_s = state["backbone"]["core"]["moe"] if is_v2 else state["core"]["moe"]
    print(f"MoE Dynamic Bias: {[round(float(b), 3) for b in jax.device_get(moe_s['expert_bias'])]}")
    load_pct = [round(float(v) / float(cfg.top_k) * 100.0, 1) for v in jax.device_get(moe_s["last_expert_load"])]
    print(f"MoE Uzman Yükü  : {load_pct}  (İdeal = %{100.0/cfg.num_experts:.1f} her uzman)")

    if tcfg.ckpt is not None:
        ckpt_path = tcfg.ckpt
    elif tcfg.save_dir is not None:
        ckpt_path = os.path.join(tcfg.save_dir, "final.npz")
    else:
        ckpt_path = f"tai_slm_{tcfg.model}_jax_folded.npz"
    if start_step < max_steps or not os.path.isfile(ckpt_path):
        _save_jax_state(ckpt_path, last_completed_step, cur_val_loss=val_loss)
    if ckpt_save_dir is not None and start_step < max_steps:
        latest_ckpt_path = os.path.join(ckpt_save_dir, "latest.npz")
        if os.path.abspath(ckpt_path) != os.path.abspath(latest_ckpt_path):
            _copy_atomic(ckpt_path, latest_ckpt_path)
    print(f"Kaydedildi   : {ckpt_path}")

    if tcfg.gen_bytes > 0:
        key, gen_key = jax.random.split(key)
        prompt = jnp.asarray([list(b"Once upon a time, there was a little ")], dtype=jnp.int32)
        gen_p, gen_s, gen_k = params, state, gen_key
        if dp_n > 1:
            gen_p, gen_s, prompt, gen_k = jax.device_put((params, state, prompt, gen_key), active_devs[0])
        gen_len = min(tcfg.gen_bytes, max(32, seq_len // 2))
        out_idx = generate_jax(tcfg.model, gen_p, gen_s, cfg, prompt, gen_k, max_new_bytes=gen_len, temperature=0.8, top_k=25)
        print(f"\n=== ÜRETİLEN METİN (TAI-SLM {tcfg.model} JAX — {params_after/1e6:.2f}M Katlanmış) ===")
        print(bytes(np.asarray(jax.device_get(out_idx[0]), dtype=np.uint8).tolist()).decode("utf-8", errors="replace"))

    return {
        "val_loss": val_loss,
        "val_bpb": val_bpb,
        "val_ppl": val_ppl,
        "bps": steady_bps,
        "ckpt": ckpt_path,
        "dp_devices": dp_n,
        "sharding": sharding_mode,
    }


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
