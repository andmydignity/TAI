import os
import sys
import time
import math
import argparse
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tai_slm import (
    build_model,
    BF16SRAdamW,
    load_memmap_bytes,
    get_batch,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)


@torch.no_grad()
def evaluate(model, val_data, batch_size=24, seq_len=512, eval_iters=25):
    model.eval()
    losses = []
    for _ in range(eval_iters):
        xb, yb = get_batch(val_data, batch_size, seq_len, device=device)
        _, _, main_loss, _ = model(xb, yb, use_mtp=False)
        losses.append(main_loss.item())
    model.train()
    mean_loss = sum(losses) / len(losses)
    return mean_loss, mean_loss / math.log(2.0), math.exp(min(mean_loss, 20.0))


def build_folded_model(cfg, arch: str = "v1"):
    m = build_model(arch, cfg).to(device=device, dtype=torch.bfloat16)
    m.set_fold_anneal(0.0)
    m.fold_all()
    return m


def parse_args():
    p = argparse.ArgumentParser(description="TAI-SLM v1.1 FP4 Quantization-Aware Distillation (QAD)")
    p.add_argument("--ckpt", type=str, default=os.path.join(REPO_ROOT, "tai_slm_bf16_folded.pt"))
    p.add_argument("--out", type=str, default=os.path.join(REPO_ROOT, "tai_slm_fp4_qad.pt"))
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--batch-size", type=int, default=24)
    return p.parse_args()


def main():
    args = parse_args()
    ckpt_path = args.ckpt
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = dict(ckpt["config"])
    arch = ckpt.get("arch", "v1")
    if arch == "v2":
        if "chunk_mtp_weight" not in cfg and not any(k.startswith("chunk_mtp_") for k in ckpt["model"]):
            cfg["chunk_mtp_weight"] = 0.0
        if "use_second_conv" not in cfg and any(".core.conv2." in k for k in ckpt["model"]):
            cfg["use_second_conv"] = True
        if "use_cross_pass_gate" not in cfg and any(".core.cross_pass_gate." in k for k in ckpt["model"]):
            cfg["use_cross_pass_gate"] = True
        if "use_post_norm" not in cfg and any(".post_norm1." in k for k in ckpt["model"]):
            cfg["use_post_norm"] = True
        if "use_foldable_ffn" not in cfg and any(".ffn.w2." in k for k in ckpt["model"]):
            cfg["use_foldable_ffn"] = True
    seq_len = cfg["seq_len"]
    data_path = ckpt.get("dataset", os.path.join(REPO_ROOT, "data", "tinystories_full_eos.bin"))
    if not os.path.isabs(data_path):
        data_path = os.path.join(REPO_ROOT, data_path)
    train_data, val_data = load_memmap_bytes(data_path, val_fraction=0.01)

    # 1) Dondurulmuş BF16 Öğretmen (Teacher)
    teacher = build_folded_model(cfg, arch=arch)
    teacher.load_state_dict(ckpt["model"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # 2) FP4 Öğrenci (Student — Triton E2M1 Block-16 + STE)
    student = build_folded_model(cfg, arch=arch)
    student.load_state_dict(ckpt["model"])
    student.enable_fp4_qad(True)

    n_params = sum(p.numel() for p in student.parameters())
    infer_params = sum(p.numel() for n, p in student.named_parameters() if not n.startswith(("mtp_projs", "chunk_mtp_")))
    fp4_mb = infer_params * 0.5 / (1024 ** 2)

    loss_bf16, bpb_bf16, ppl_bf16 = evaluate(teacher, val_data, batch_size=args.batch_size, seq_len=seq_len)
    loss_ptq, bpb_ptq, ppl_ptq = evaluate(student, val_data, batch_size=args.batch_size, seq_len=seq_len)

    print(f"GPU        : {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
    print(f"Mimari     : TAI-SLM {arch}")
    print(f"FP4 QAD    : Triton NVFP4 E2M1 (Block=16) + KL Distillation (Teacher=BF16 -> Student=FP4)")
    print(f"Boyut      : {n_params/1e6:.2f}M param (Infer: {infer_params/1e6:.2f}M) -> FP4 dağıtım ağırlık boyutu ≈ {fp4_mb:.2f} MB!")
    print("-" * 88)
    print(f"1) BF16 Öğretmen (Referans)     : ValLoss={loss_bf16:.4f} | BPB={bpb_bf16:.2f} | PPL={ppl_bf16:.2f}")
    print(f"2) Düz FP4 PTQ (Eğitimsiz)      : ValLoss={loss_ptq:.4f} | BPB={bpb_ptq:.2f} | PPL={ppl_ptq:.2f}  (+{loss_ptq - loss_bf16:.4f} kayıp)")
    print("-" * 88, flush=True)

    # 3) FP4 QAD Eğitimi (kısa token bütçesi: KL + CE)
    qad_steps = args.steps
    batch_size = args.batch_size
    temp = 1.5
    beta_kl = 0.7
    opt = BF16SRAdamW(student.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.0, use_sr=True)

    t0 = time.perf_counter()
    for step in range(1, qad_steps + 1):
        lr = 4e-4 * 0.5 * (1.0 + math.cos(math.pi * (step / qad_steps)))
        for g in opt.param_groups:
            g["lr"] = max(lr, 4e-5)

        xb, yb = get_batch(train_data, batch_size, seq_len, device=device)
        opt.zero_grad(set_to_none=True)

        with torch.no_grad():
            t_logits, _, _, _ = teacher(xb, targets=None, use_mtp=False)

        s_logits, _, s_ce, _ = student(xb, yb, use_mtp=False)

        t_probs = F.softmax(t_logits.float() / temp, dim=-1)
        s_log_probs = F.log_softmax(s_logits.float() / temp, dim=-1)
        kl_loss = F.kl_div(s_log_probs, t_probs, reduction="batchmean") / seq_len * (temp * temp)

        loss = (1.0 - beta_kl) * s_ce + beta_kl * kl_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        student.update_moe_biases()

        if step % 50 == 0:
            vl, vb, vp = evaluate(student, val_data, batch_size=batch_size, seq_len=seq_len, eval_iters=16)
            print(f"QAD Step {step:3d}/{qad_steps} | KL: {kl_loss.item():.4f} | FP4 ValLoss: {vl:.4f} (BPB {vb:.2f}, PPL {vp:.2f})", flush=True)

    dt = time.perf_counter() - t0
    loss_qad, bpb_qad, ppl_qad = evaluate(student, val_data, batch_size=args.batch_size, seq_len=seq_len, eval_iters=30)

    print("-" * 88)
    print(f"3) FP4 QAD Sonrası ({dt:.1f}s)       : ValLoss={loss_qad:.4f} | BPB={bpb_qad:.2f} | PPL={ppl_qad:.2f}  (BF16 farkı: {loss_qad - loss_bf16:+.4f})")
    recov = (loss_ptq - loss_qad) / max(loss_ptq - loss_bf16, 1e-6) * 100
    print(f"--> FP4 QAD, PTQ kaybının %{recov:.1f}'ini geri kurtardı!")

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save({"arch": arch, "model": student.state_dict(), "config": cfg, "fp4_qad": True}, args.out)

    idx = torch.tensor([list(b"Once upon a time, there was a little ")], dtype=torch.long, device=device)
    out_idx = student.generate(idx, max_new_bytes=360, temperature=0.8, top_k=25)
    print(f"\n=== ÜRETİLEN HİKÂYE (TAI-SLM {arch} — 4-Bit FP4 QAD!) ===")
    print(bytes(out_idx[0].tolist()).decode("utf-8", errors="replace"))


if __name__ == "__main__":
    main()
