# TAI-SLM (v1.1 & v2 — Proto-Library)

Tokenizer'sız (ham UTF-8 byte akışı, `vocab=256`), az parametreyle yüksek veri/bellek verimliliği, olay-güdümlü akışkan çıkarım ve 4-bit (NVFP4 E2M1) dağıtım için tasarlanmış bağımsız proto-library paketi.

- **v1.1 ([SPEC.md](SPEC.md)):** Sabit 16-Byte BLT + 2-Tur Looped Sparse MoE (`8E Top-2`, Aux-Loss-Free Dynamic Bias, Cross-Loop Cooldown) + Eğitim İçi `3→2` Matris Katlama + Byte-MTP.
- **v2 ([SPEC_v2.md](SPEC_v2.md)):** Rekürsif **H-Net Dynamic Chunking** (`1-Stage` & `2-Stage`) + Autotuned `triton_causal_ema_scan` + **Sadeleştirilmiş Global Core (`1×ShortConv + Dar SWA + Tam-dX MoE`)** + **Byte-Grounded Chunk-Level MTP (`CMTP w=0.20`)** + **`Event-Driven Streaming Cache` (`use_cache=True` varsayılan)** + **Saf JAX/TPU v6e Portu** ve çift yönlü kayıpsız `.pt ↔ .npz` checkpoint çevirici.

---

## Dizin Yapısı

```text
TAI/
├── tai_slm/                 # Doğrudan kopyalanabilir bağımsız proto-library paketi
│   ├── __init__.py          # Birleşik fabrika build_model("v1"|"v2") & opsiyonel Torch guard
│   ├── kernels.py           # Autotuned Triton (Sparse MoE, ShortConv, Causal EMA, FP4 E2M1, BF16-SR Muon/AdamW) + CPU fallback
│   ├── model.py             # v1.1 (TAISLM) ve ortak bloklar (FoldableFFN, HeadWiseGatedAttention, HierarchicalLoopedMoE)
│   ├── model_v2.py          # v2 (TAISLMv2, HNetStage, ChunkRouter, CMTP, prefill_stream/decode_step/generate_stream)
│   ├── jax_slm.py           # Sıfır Flax/Optax/Torch bağımlılıklı saf JAX/XLA v1.1 & v2 + Streaming Cache (jax.lax.cond)
│   ├── ckpt_convert.py      # Kayıpsız çift yönlü JAX (.npz uint16-BF16) <-> PyTorch (.pt strict=True) çevirici
│   └── data.py              # Sıfır-RAM np.memmap yükleyici & pinned AsyncMemmapPrefetcher
├── scripts/
│   ├── train_pretrain.py    # PyTorch/Triton 2-Fazlı CUDA Graph + Eğitim İçi 3->2 Katlama (--model v1|v2)
│   ├── train_pretrain_jax.py# JAX/XLA (TPU v6e / GPU / CPU) 2-Fazlı @jax.jit pretraining
│   └── train_fp4_qad.py     # BF16 Öğretmen -> NVFP4 E2M1 (Block=16) Öğrenci KL QAD damıtma
├── tests/
│   ├── test_kernels.py      # Triton kernel doğruluk, gradyan, BF16-SR ve hız testleri
│   ├── test_streaming_v2.py # PyTorch v2 Streaming Cache (1-Stage/2-Stage FP32/BF16 parite + GPU/CPU hız)
│   └── test_jax_parity.py   # JAX primitif, v1/v2 tam model, katlama, .npz<->.pt round-trip ve JAX streaming testleri
├── SPEC.md                  # v1.1 mimari spesifikasyonu
└── SPEC_v2.md               # v2 H-Net + CMTP + Streaming spesifikasyonu
```

---

## Başka Projede Kullanım (Kopyala-Yapıştır Proto-Library)

`tai_slm/` paketi yalnızca göreli importlar kullanır; kurulum gerektirmez:

```bash
cp -r tai_slm /hedef/proje/
```

### PyTorch / Triton (v2 Örneği)

```python
import torch
from tai_slm import TAISLMv2Config, build_model, BF16SRMuonHybrid, split_muon_adam_params

cfg = TAISLMv2Config(seq_len=4096, target_ratios=(4.0,))
model = build_model("v2", cfg).to(device="cuda", dtype=torch.bfloat16)

muon_p, adam_p = split_muon_adam_params(model)
opt = BF16SRMuonHybrid(muon_p, adam_p, lr=8e-3, adam_lr=2.5e-3, use_sr=True)

# ... eğitim içinde alpha == 0.0 anında:
model.fold_all()             # 3 -> 2 kesin matris katlama
model.enable_fp4_qad(True)   # NVFP4 E2M1 (Block=16) + STE (chunk_router & lm_head BF16 kalır)

# Olay-güdümlü streaming üretim (varsayılan use_cache=True -> b_t==0 adımlarında GlobalBackbone atlanır):
out = model.generate(idx, max_new_bytes=300)
```

### Saf JAX / TPU v6e (Flax / Optax / PyTorch Olmadan)

```python
import jax, jax.numpy as jnp
from tai_slm.jax_slm import JaxV2Config, init_jax_model, apply_jax_model, init_muon_hybrid_state, muon_hybrid_step, fold_params_and_opt, generate_jax

(params, state), cfg = init_jax_model("v2", JaxV2Config(seq_len=4096), jax.random.PRNGKey(42), dtype=jnp.bfloat16)
opt_state = init_muon_hybrid_state(params)
# Eğitim sonrası katlama & XLA streaming üretim (jax.lax.cond):
params, opt_state = fold_params_and_opt(params, opt_state)
out = generate_jax("v2", params, state, cfg, prompt_jnp, jax.random.PRNGKey(0), max_new_bytes=200)
```

---

## Komutlar

```bash
# Doğrulama test paketleri
python3 tests/test_kernels.py
python3 tests/test_streaming_v2.py
python3 tests/test_jax_parity.py

# Pretraining (PyTorch + 2-Fazlı CUDA Graph + Eğitim İçi Katlama)
python3 scripts/train_pretrain.py --model v2 --seq-len 4096 --batch-size 4 --steps 1200

# Pretraining (Saf JAX / TPU v6e / CPU)
python3 scripts/train_pretrain_jax.py --model v2 --seq-len 4096 --batch-size 16 --steps 1500

# NVFP4 QAD Damıtma (4-Bit)
python3 scripts/train_fp4_qad.py --ckpt tai_slm_v2_bf16_folded_4096b_cmtp.pt --out tai_slm_v2_fp4_qad_4096b.pt --steps 250 --batch-size 4

# Çift yönlü kayıpsız checkpoint dönüştürme (.npz <-> .pt)
python3 -m tai_slm.ckpt_convert --in model.npz --out model.pt
```

---

## Ölçülen RTX 3050 (4 GB VRAM) & CPU Sonuçları (TinyStories, 4096B Bağlam)

### 1. Eğitim ve 4-Bit NVFP4 QAD (`1200` adım BF16, `~19.7M` byte)
| Konfigürasyon | Inference Param | `40` Sabit Val `Loss` / `BPB` / `PPL` | Notlar |
| --- | :---: | :---: | --- |
| **TAI-SLM v2 Baseline** *(H-Net, `4096B`)* | `5.56M` | `0.6775` / `0.98` / `1.97` | Ort. chunk `4.76B`, `LoopDiff=0.194` |
| **TAI-SLM v2 + CMTP** *(`w=0.20`)* | `5.56M` | `0.6665` / `0.96` / `1.95` | `40/40` vs Base (`t=-17.93`), `LoopDiff=0.303`, `73.3k B/s`, `1598 MB` VRAM |
| **TAI-SLM v2 (Sadeleştirilmiş — Varsayılan)** *(`1×ShortConv + Tam-dX MoE`)* | **`5.23M`** | **`0.6629`** / **`0.96`** / **`1.94`** | `33/40` vs CMTP (`t=-5.70`), `-0.33M` param, **`79.9k B/s`**, **`1505 MB` VRAM** |
| **4-Bit NVFP4 QAD** *(BF16 v2+CMTP → FP4, `250` adım, `80.8s`)* | `5.56M` *(~`2.65 MB` FP4)* | `0.6738` / `0.97` / `1.96` *(eval 30b)* | Düz FP4 PTQ (`0.6975`) kaybının **`%79.6`'sını** kurtardı (`+0.0061` vs `0.6677` öğretmen) |

### 2. Event-Driven Streaming Cache Hızı (`use_cache=False` vs `use_cache=True`)
| Platform / Senaryo | Recompute (`False`) | **StreamCache (`True`)** | Hızlanma | Global Skip (`b_t=0`) |
| --- | ---: | ---: | ---: | :---: |
| **GPU RTX 3050** (`37B + 512B`, BF16) | `69.4 B/s` (`7.38s`) | **`190.0 B/s`** (`2.69s`) | **`2.7x`** | `%75.7` |
| **GPU RTX 3050** (`2048B + 512B`, BF16) | `74.5 B/s` (`6.88s`) | **`207.3 B/s`** (`2.47s`) | **`2.8x`** | `%81.8` *(Cache: `3.09 MB`)* |
| **CPU** (`512B + 128B`, PyTorch FP32) | `18.7 B/s` (`6.84s`) | **`333.1 B/s`** (`0.38s`) | **`17.8x`** | `%78.0` |
| **JAX CPU XLA** (`generate_jax` v2, FP32) | `1.0 B/s` (`16.06s/16B`) | **`50.2 B/s`** (`0.96s/48B`) | **`50.4x`** | *Tek `@jax.jit` recompile=0* |
