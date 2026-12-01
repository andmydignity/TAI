import os
import sys
import time
import math
import argparse
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tai_slm import (
    TAISLMConfig,
    TAISLMv2Config,
    build_model,
    BF16SRMuonHybrid,
    split_muon_adam_params,
    load_memmap_bytes,
    get_batch,
    AsyncMemmapPrefetcher,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)


@torch.no_grad()
def evaluate(model, val_mm, batch_size=24, seq_len=512, eval_iters=20):
    model.eval()
    losses = []
    loop_diffs = []
    for _ in range(eval_iters):
        xb, yb = get_batch(val_mm, batch_size, seq_len, device=device)
        _, _, main_loss, loop_probs = model(xb, yb, use_mtp=False, return_loop_probs=True)
        losses.append(main_loss.item())
        if len(loop_probs) >= 2:
            loop_diffs.append((loop_probs[0] - loop_probs[1]).abs().sum().item() / 2.0)
    model.train()
    mean_loss = sum(losses) / len(losses)
    bpb = mean_loss / math.log(2.0)
    ppl = math.exp(min(mean_loss, 20.0))
    ldiff = sum(loop_diffs) / len(loop_diffs) if loop_diffs else 0.0
    return mean_loss, bpb, ppl, ldiff


def parse_args():
    p = argparse.ArgumentParser(description="TAI-SLM v1.1 / v2 BF16+SR Muon Hybrid Pretraining with In-Training Folding")
    p.add_argument("--model", choices=["v1", "v2"], default="v1")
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
    p.add_argument("--preset", choices=["5m", "19m", "36m", "61m", "101m"], default=None)
    p.add_argument("--d-local", type=int, default=None)
    p.add_argument("--d-global", type=int, default=None)
    p.add_argument("--n-heads", type=int, default=None)
    p.add_argument("--d-expert", type=int, default=None)
    p.add_argument("--num-experts", type=int, default=None)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--num-loops", type=int, default=2)
    p.add_argument("--gen-bytes", type=int, default=360)
    p.add_argument("--fold-warmup", type=int, default=25)
    p.add_argument("--no-cuda-graph", action="store_true")
    p.add_argument("--data", type=str, default=os.path.join(REPO_ROOT, "data", "tinystories_full_eos.bin"))
    p.add_argument("--ckpt", type=str, default=None)
    return p.parse_args()


PRESETS = {
    "5m":   dict(d_local=192, d_global=256,  n_heads=4,  d_expert=512,  num_experts=8),
    "19m":  dict(d_local=256, d_global=512,  n_heads=8,  d_expert=1024, num_experts=8),
    "36m":  dict(d_local=320, d_global=640,  n_heads=8,  d_expert=1280, num_experts=12),
    "61m":  dict(d_local=384, d_global=768,  n_heads=12, d_expert=1536, num_experts=16),
    "101m": dict(d_local=384, d_global=768,  n_heads=12, d_expert=2048, num_experts=24),
}


def main():
    args = parse_args()
    data_path = args.data
    train_mm, val_mm = load_memmap_bytes(data_path, val_fraction=0.01)

    seq_len = args.seq_len
    patch_size = args.patch_size
    batch_size = args.batch_size
    grad_accum = max(1, int(args.grad_accum))
    max_steps = args.steps
    max_lr = 2.5e-3
    min_lr = 2e-4
    use_cuda_graph = (not args.no_cuda_graph) and (device.type == "cuda")

    base = PRESETS[args.preset] if args.preset is not None else PRESETS["5m"]
    d_local = args.d_local if args.d_local is not None else base["d_local"]
    d_global = args.d_global if args.d_global is not None else base["d_global"]
    n_heads = args.n_heads if args.n_heads is not None else base["n_heads"]
    d_expert = args.d_expert if args.d_expert is not None else base["d_expert"]
    num_experts = args.num_experts if args.num_experts is not None else base["num_experts"]

    is_v2 = args.model == "v2"
    if is_v2:
        cfg = TAISLMv2Config(
            vocab_size=256,
            seq_len=seq_len,
            target_ratios=args.target_ratios,
            ratio_loss_weight=args.ratio_loss_weight,
            d_local=d_local,
            d_global=d_global,
            n_heads=n_heads,
            d_expert=d_expert,
            num_experts=num_experts,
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
        cfg = TAISLMConfig(
            vocab_size=256,
            seq_len=seq_len,
            patch_size=patch_size,
            d_local=d_local,
            d_global=d_global,
            n_heads=n_heads,
            d_expert=d_expert,
            num_experts=num_experts,
            top_k=args.top_k,
            num_loops=args.num_loops,
            mtp_depth=3,
        )
    model = build_model(args.model, cfg).to(device=device, dtype=torch.bfloat16)

    if use_cuda_graph:
        model.set_dual_stream(False)

    params_before = sum(p.numel() for p in model.parameters())
    mb_before = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    muon_params, adam_params = split_muon_adam_params(model)
    n_muon = sum(p.numel() for p in muon_params)
    n_adam = sum(p.numel() for p in adam_params)

    print(f"GPU          : {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
    print(f"Veri Seti    : {os.path.basename(data_path)} ({len(train_mm)/1e9:.2f} GB train / {len(val_mm)/1e6:.1f} MB val, memmap)")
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
        print(f"Model        : TAI-SLM v2 (H-Net ratios={cfg.target_ratios}, M_cap={caps}, {seq_len}B ctx, T={cfg.num_loops} Loop, {conv_tag}ShortConv+SWA, {cfg.num_experts}E Top-{cfg.top_k}, {mtp_tag}{cmtp_hdr}, {norm_tag}, {ffn_tag})")
    else:
        print(f"Model        : TAI-SLM v1.1 ({patch_size}B BLT, {seq_len}B ctx, T={cfg.num_loops} Loop, 2xShortConv+SWA, {cfg.num_experts}E Top-{cfg.top_k}, Byte-MTP)")
    print(f"Eğitim Param : {params_before / 1e6:.2f}M (Muon: {n_muon/1e6:.2f}M @ 4B/p | AdamW: {n_adam/1e6:.2f}M @ 8B/p) | BF16: {mb_before:.2f} MB")
    if not use_cuda_graph:
        cg_str = "OFF (Eager)"
    elif is_v2 and (not cfg.use_foldable_ffn):
        cg_str = "ON (Tek-Faz: Baştan 2L [F])"
    else:
        cg_str = "ON (2-Faz: [3L] + Katlanmış [F])"
    ga_str = f" | GA: {grad_accum} (Eff: {batch_size * seq_len * grad_accum // 1024}KB/step)" if grad_accum > 1 else ""
    print(f"Optimizer    : BF16SRMuonHybrid (SR=ON) | CUDA Graph: {cg_str}{ga_str} | Steps: {max_steps}")
    print("-" * 98, flush=True)

    opt = BF16SRMuonHybrid(
        muon_params, adam_params,
        lr=8e-3, momentum=0.95,
        adam_lr=max_lr, adam_betas=(0.9, 0.95),
        weight_decay=1e-2, use_sr=True,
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

    prefetcher = AsyncMemmapPrefetcher(train_mm, batch_size, seq_len, device)
    try:
        for step in range(1, max_steps + 1):
            # 1) 3 -> 2 Matris Katlama Çizelgesi (Plain 2L iken baştan alpha=0.0; katlamalıda v1: %25-%80, v2: %40-%85)
            if is_v2 and (not cfg.use_foldable_ffn):
                alpha = 0.0
            else:
                fold_s1 = int(max_steps * (0.40 if is_v2 else 0.25))
                fold_s2 = int(max_steps * (0.85 if is_v2 else 0.80))
                if step <= fold_s1:
                    alpha = 1.0
                elif step < fold_s2:
                    p = (step - fold_s1) / (fold_s2 - fold_s1)
                    alpha = 0.5 * (1.0 + math.cos(math.pi * p))
                else:
                    alpha = 0.0

            # alpha == 0.0 olduğu anda eğitim içi fiziksel 3->2 katlama!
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
                xb_chk, _ = get_batch(val_mm, min(8, batch_size), seq_len, device=device)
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

            # 2) LR Schedule (warmup + cosine + katlama sonrası mini-warmup)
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

            opt.set_lr_scale(lr_scale)

            # Saf eğitim süresi ölçümü (ilk 4 warmup/capture adımı ve evaluate() molaları hariç)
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
                        from contextlib import nullcontext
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
                        # İlk mikro-batch yakalamada işlendi; kalan grad_accum-1 mikro-batch'i tamamla
                        for _ in range(grad_accum - 1):
                            xb, yb = prefetcher.next()
                            static_xb.copy_(xb, non_blocking=True)
                            static_yb.copy_(yb, non_blocking=True)
                            graph_micro.replay()
                        # _accum_steps tüm grad_accum mikro-batch'lerini yansıtsın (graph_opt doğru bölsün)
                        if hasattr(model, "core") and hasattr(model.core, "moe") and model.core.moe._accum_steps > 0:
                            model.core.moe._accum_steps *= grad_accum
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
                val_loss, val_bpb, val_ppl, ldiff = evaluate(model, val_mm, batch_size, seq_len)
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

    # Güvenlik yedeği (schedule alpha=0.0'a hiç ulaşmadıysa)
    if not is_folded:
        model.eval()
        xb_chk, _ = get_batch(val_mm, min(8, batch_size), seq_len, device=device)
        with torch.no_grad():
            logits_before, _, _, _ = model(xb_chk, targets=None, use_mtp=False)
        model.fold_all()
        with torch.no_grad():
            logits_after, _, _, _ = model(xb_chk, targets=None, use_mtp=False)
            fold_err = (logits_before.float() - logits_after.float()).abs().max().item()
        params_after = sum(p.numel() for p in model.parameters())
        mb_after = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)

    val_loss, val_bpb, val_ppl, ldiff = evaluate(model, val_mm, batch_size, seq_len, eval_iters=30)

    print("-" * 98)
    if is_v2 and (not cfg.use_foldable_ffn):
        fold_info = "Yok (Baştan 2L)"
    else:
        fold_info = f"Step {fold_step}" if fold_step is not None else "Eğitim Sonu"
    print(f"FİNAL ÖZET (Katlama: {fold_info}, Fold Max Err BF16: {fold_err:.4f})")
    print(f"Parametreler : {params_before/1e6:.2f}M ({mb_before:.2f} MB)  -->  {params_after/1e6:.2f}M ({mb_after:.2f} MB)  [-{(1 - params_after/params_before)*100:.1f}%]")
    print(f"Katlanmış Final Val: Loss={val_loss:.4f} | BPB={val_bpb:.2f} | PPL={val_ppl:.2f} | Tur1-Tur2 Farkı={ldiff:.3f}")
    steady_bps = (timed_steps * bytes_per_step) / train_time if train_time > 0 else 0.0
    print(f"Saf Eğitim Hızı (Step 5..{max_steps}): {steady_bps/1000:.1f}k B/s ({train_time:.2f}s / {timed_steps} step)")
    print(f"MoE Dynamic Bias: {[round(b, 3) for b in model.core.moe.expert_bias.tolist()]}")
    load_pct = [round(v / float(cfg.top_k) * 100.0, 1) for v in model.core.moe.last_expert_load.tolist()]
    print(f"MoE Uzman Yükü  : {load_pct}  (İdeal = %{100.0/cfg.num_experts:.1f} her uzman)")

    if args.ckpt is not None:
        ckpt_path = args.ckpt
    elif is_v2:
        cmtp_suf = "" if cfg.chunk_mtp_weight > 0.0 else "_nocmtp"
        ckpt_name = f"tai_slm_v2_bf16_folded{cmtp_suf}.pt" if seq_len == 512 else f"tai_slm_v2_bf16_folded_{seq_len}b{cmtp_suf}.pt"
        ckpt_path = os.path.join(REPO_ROOT, ckpt_name)
    else:
        ckpt_name = "tai_slm_bf16_folded.pt" if patch_size == 16 else f"tai_slm_bf16_folded_p{patch_size}.pt"
        ckpt_path = os.path.join(REPO_ROOT, ckpt_name)
    ckpt_dir = os.path.dirname(os.path.abspath(ckpt_path))
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
    torch.save({
        "arch": args.model,
        "model": model.state_dict(),
        "folded": True,
        "dataset": data_path,
        "config": cfg.to_dict(),
    }, ckpt_path)

    # Canlı metin üretimi
    idx = torch.tensor([list(b"Once upon a time, there was a little ")], dtype=torch.long, device=device)
    out_idx = model.generate(idx, max_new_bytes=args.gen_bytes, temperature=0.8, top_k=25)
    ver_label = "TAI-SLM v2" if is_v2 else "TAI-SLM v1.1"
    print(f"\n=== ÜRETİLEN HİKÂYE ({ver_label} — {params_after/1e6:.2f}M BF16 Katlanmış) ===")
    print(bytes(out_idx[0].tolist()).decode("utf-8", errors="replace"))


if __name__ == "__main__":
    main()
