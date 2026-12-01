# TAI-SLM (v1.1 & v2 — Proto-Library)

Tokenizer'sız (ham UTF-8 byte akışı, `vocab=256`), az parametreyle yüksek veri/bellek verimliliği, olay-güdümlü akışkan çıkarım ve 4-bit (NVFP4 E2M1) dağıtım için tasarlanmış bağımsız proto-library paketi.

- **v1.1 ([SPEC.md](SPEC.md)):** Sabit 16-Byte BLT + 2-Tur Looped Sparse MoE (`8E Top-2`, Aux-Loss-Free Dynamic Bias, Cross-Loop Cooldown) + Eğitim İçi `3→2` Matris Katlama + Byte-MTP.
- **v2 ([SPEC_v2.md](SPEC_v2.md)):** Rekürsif **H-Net Dynamic Chunking** (`1-Stage` & `2-Stage`) + Autotuned `triton_causal_ema_scan` + **Plain 2L-FFN + Saf Pre-Norm** *(tek-fazlı eğitim, sıfır katlama hatası)* + **Sadeleştirilmiş Global Core (`1×ShortConv + Dar SWA + Tam-dX MoE`)** + **Byte-Grounded Chunk-Level MTP (`CMTP w=0.20`)** + **`Event-Driven Streaming Cache` (`use_cache=True` varsayılan)** + **Saf JAX/TPU v6e Portu** ve çift yönlü kayıpsız `.pt ↔ .npz` checkpoint çevirici.

---

## Dizin Yapısı

```text
TAI/
├── tai_slm/                 # Doğrudan kopyalanabilir bağımsız proto-library paketi
│   ├── __init__.py          # Birleşik fabrika build_model("v1"|"v2") & opsiyonel Torch guard
│   ├── kernels.py           # Autotuned Triton (Sparse MoE, ShortConv, Causal EMA, FP4 E2M1, BF16-SR Muon/AdamW) + CPU fallback
│   ├── model.py             # v1.1 (TAISLM) ve ortak bloklar (FoldableFFN, HeadWiseGatedAttention, HierarchicalLoopedMoE)
│   ├── model_v2.py          # v2 (TAISLMv2: Plain 2L-FFN + Pre-Norm varsayılan, HNetStage, ChunkRouter, CMTP, Streaming)
│   ├── jax_slm.py           # Sıfır Flax/Optax/Torch bağımlılıklı saf JAX/XLA v1.1 & v2 + Streaming Cache (jax.lax.cond)
│   ├── ckpt_convert.py      # Kayıpsız çift yönlü JAX (.npz uint16-BF16) <-> PyTorch (.pt strict=True) çevirici
│   └── data.py              # Sıfır-RAM np.memmap yükleyici & pinned AsyncMemmapPrefetcher
├── scripts/
│   ├── train_pretrain.py    # PyTorch/Triton Tek-Fazlı v2 / 2-Fazlı v1.1 CUDA Graph pretraining (--model v1|v2)
│   ├── train_pretrain_jax.py# JAX/XLA (TPU v6e / GPU / CPU) Tek-Fazlı v2 / 2-Fazlı v1.1 @jax.jit pretraining
│   └── train_fp4_qad.py     # BF16 Öğretmen -> NVFP4 E2M1 (Block=16) Öğrenci KL QAD damıtma
├── tests/
│   ├── test_kernels.py      # Triton kernel doğruluk, gradyan, BF16-SR ve hız testleri
│   ├── test_streaming_v2.py # PyTorch v2 Streaming Cache (1-Stage/2-Stage FP32/BF16 parite + GPU/CPU hız)
│   └── test_jax_parity.py   # JAX primitif, v1/v2 tam model, katlama, .npz<->.pt round-trip ve JAX streaming testleri
├── SPEC.md                  # v1.1 mimari spesifikasyonu
└── SPEC_v2.md               # v2 H-Net + Plain 2L-FFN + Pre-Norm + CMTP spesifikasyonu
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

# v2 Plain 2L-FFN + Pre-Norm ile baştan tek-fazlı eğitilir; doğrudan FP4 QAD açılabilir:
model.enable_fp4_qad(True)   # NVFP4 E2M1 (Block=16) + STE (chunk_router & lm_head BF16 kalır)

# Olay-güdümlü streaming üretim (varsayılan use_cache=True -> b_t==0 adımlarında GlobalBackbone atlanır):
out = model.generate(idx, max_new_bytes=300)
```

### Saf JAX / TPU v6e (Flax / Optax / PyTorch Olmadan)

```python
import jax, jax.numpy as jnp
from tai_slm.jax_slm import JaxV2Config, init_jax_model, apply_jax_model, init_muon_hybrid_state, muon_hybrid_step, generate_jax

(params, state), cfg = init_jax_model("v2", JaxV2Config(seq_len=4096), jax.random.PRNGKey(42), dtype=jnp.bfloat16)
opt_state = init_muon_hybrid_state(params)
# XLA olay-güdümlü streaming üretim (jax.lax.cond):
out = generate_jax("v2", params, state, cfg, prompt_jnp, jax.random.PRNGKey(0), max_new_bytes=200)
```

---

## Komutlar

```bash
# Doğrulama test paketleri
python3 tests/test_kernels.py
python3 tests/test_streaming_v2.py
python3 tests/test_jax_parity.py

# Pretraining (PyTorch + Tek-Fazlı CUDA Graph; klasik 3->2 + SandwichNorm için: --fold --post-norm)
python3 scripts/train_pretrain.py --model v2 --seq-len 4096 --batch-size 4 --steps 1200

# Pretraining (Saf JAX / TPU v6e / CPU)
python3 scripts/train_pretrain_jax.py --model v2 --seq-len 4096 --batch-size 16 --steps 1500

# NVFP4 QAD Damıtma (4-Bit)
python3 scripts/train_fp4_qad.py --ckpt tai_slm_v2_bf16_folded_4096b.pt --out tai_slm_v2_fp4_qad_4096b.pt --steps 250 --batch-size 4

# Çift yönlü kayıpsız checkpoint dönüştürme (.npz <-> .pt)
python3 -m tai_slm.ckpt_convert --in model.npz --out model.pt
```

---

## Ölçülen RTX 3050 (4 GB VRAM) & CPU Sonuçları (TinyStories, 4096B Bağlam)

### 1. Eğitim ve 4-Bit NVFP4 QAD (`1200` adım BF16, `~19.7M` byte, `40` sabit doğrulama batch'i = `655,360` byte)
| Konfigürasyon | Inference Param | Val `Loss` / `BPB` / `PPL` | Notlar |
| --- | :---: | :---: | --- |
| **TAI-SLM v2 Baseline** *(H-Net, `4096B`)* | `5.56M` | `0.6775` / `0.98` / `1.97` | Ort. chunk `4.76B`, `LoopDiff=0.194` |
| **TAI-SLM v2 + CMTP** *(`w=0.20`)* | `5.56M` | `0.6665` / `0.96` / `1.95` | `40/40` vs Base (`t=-17.93`), `LoopDiff=0.303`, `73.3k B/s`, `1598 MB` VRAM |
| **TAI-SLM v2 Slim** *(`1×ShortConv + Tam-dX MoE`, `3→2`)* | `5.23M` | `0.6629` / `0.96` / `1.94` | `33/40` vs CMTP (`t=-5.70`), `79.9k B/s`, `1505 MB` VRAM |
| **A/B: Plain 2L-FFN** *(`Post-Norm` var)* | `5.23M` | **`0.6437`** / **`0.93`** / **`1.90`** | `40/40` vs Slim (`t=-29.67`), `86.0k B/s`, `1349 MB` VRAM (`FP4 QAD=0.6420`) |
| **TAI-SLM v2 (Varsayılan — Plain 2L-FFN + Saf Pre-Norm)** | **`5.22M`** | **`0.6449`** / **`0.93`** / **`1.91`** | **`40/40`** vs Slim (`t=-30.83`), **`104.2k B/s` (`+30.4%`)**, **`1229 MB` VRAM (`-276 MB`)**, GPU `227.4 B/s` |
| **4-Bit NVFP4 QAD** *(v2 Varsayılan BF16 → FP4, `250` adım, `69.0s`)* | `5.22M` *(~`2.49 MB` FP4)* | **`0.6434`** / **`0.93`** / **`1.90`** | **`40/40`** vs Slim BF16 (`t=-31.81`), Düz PTQ (`0.6612`) üstünde **`%109.5`** geri kazanım |

### 2. Event-Driven Streaming Cache Hızı (`use_cache=False` vs `use_cache=True`)
| Platform / Senaryo | Recompute (`False`) | **StreamCache (`True`)** | Hızlanma | Global Skip (`b_t=0`) |
| --- | ---: | ---: | ---: | :---: |
| **GPU RTX 3050** (`37B + 512B`, BF16) | `69.4 B/s` (`7.38s`) | **`190.0 B/s`** (`2.69s`) | **`2.7x`** | `%75.7` |
| **GPU RTX 3050** (`2048B + 512B`, BF16) | `74.5 B/s` (`6.88s`) | **`207.3 B/s`** (`2.47s`) | **`2.8x`** | `%81.8` *(Cache: `3.09 MB`)* |
| **CPU** (`512B + 128B`, PyTorch FP32) | `18.7 B/s` (`6.84s`) | **`333.1 B/s`** (`0.38s`) | **`17.8x`** | `%78.0` |
| **JAX CPU XLA** (`generate_jax` v2, FP32) | `1.0 B/s` (`16.06s/16B`) | **`50.2 B/s`** (`0.96s/48B`) | **`50.4x`** | *Tek `@jax.jit` recompile=0* |
