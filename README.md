# TAI-SLM (v1.1 & v2 — Proto-Library)

Tokenizer'sız (ham UTF-8 byte akışı, `vocab=256`), az parametreyle yüksek veri/bellek verimliliği, olay-güdümlü akışkan çıkarım ve 4-bit (NVFP4 E2M1) dağıtım için tasarlanmış bağımsız proto-library paketi.

- **v1.1 ([SPEC.md](SPEC.md)):** Sabit 16-Byte BLT + 2-Tur Looped Sparse MoE (`8E Top-2`, Aux-Loss-Free Dynamic Bias, Cross-Loop Cooldown) + Eğitim İçi `3→2` Matris Katlama + Byte-MTP.
- **v2 ([SPEC_v2.md](SPEC_v2.md)):** Rekürsif **H-Net Dynamic Chunking** (`1-Stage` & `2-Stage`) + Autotuned `triton_causal_ema_scan` + **Plain 2L-FFN + Saf Pre-Norm** *(tek-fazlı eğitim, sıfır katlama hatası)* + **Sadeleştirilmiş Global Core (`1×ShortConv + Dar SWA + Tam-dX MoE`)** + **Byte-Grounded Chunk-Level MTP (`CMTP w=0.20`)** + **Kalıcı Sınırlı N-Aşamalı CUDA Graph + Graf-İçi Örnekleme Streaming Cache (`use_cache=True` varsayılan)** + **4 Fused Triton Attention/Decode Çekirdeği (`QKV+QKNorm+RoPE` BSHD, `HeadGateTranspose`, `ShortConvStep`, `MoEStepSingle`)** + **Opsiyonel Ölçekleme (`GQA`, `QK-Norm`, `rope_theta`, `swa_window`, `GlobalBackbone` derinliği, MoE `bias_lr` cooldown, `--grad-checkpoint`)** + **Donanım-Algılamalı Rowwise FP8 Eğitim (`--fp8 auto|on|off|emulate`, `E4M3` Fwd / `E5M2` Bwd)** + **Saf JAX/TPU v5e-8 & v6e Portu (`jax.shard_map` 8-çip Data Parallel `--jax-devices`, Sıfır-Sync `@jax.jit` prefill, `jax.lax.fori_loop` bucketed decode, BF16 MoE & NVFP4 E2M1 QAD + Baking)** ve çift yönlü kayıpsız `.pt ↔ .npz` checkpoint çevirici.

---

## Dizin Yapısı

```text
TAI/
├── pyproject.toml           # PEP 621 paket tanımı (opsiyonel [torch] / [jax] ekstraları; pip install -e .)
├── tai_slm/                 # Doğrudan kopyalanabilir veya kurulabilir bağımsız proto-library paketi
│   ├── __init__.py          # Birleşik fabrika build_model("v1"|"v2"), TrainConfig, train(), ByteSource & opsiyonel Torch guard
│   ├── kernels.py           # Triton (Sparse MoE PadSkip & StepSingle, Strided ShortConv & StepInplace, Causal EMA, Plain 2L-FFN, Fused QKV+QKNorm+RoPE BSHD, HeadGateTranspose, CosineBoundary, ChunkedCE, FP4 E2M1, Rowwise FP8, Grouped BF16-SR Muon/AdamW)
│   ├── model.py             # v1.1 (TAISLM) ve ortak bloklar (FoldableFFN, HeadWiseGatedAttention, HierarchicalLoopedMoE)
│   ├── model_v2.py          # v2 (TAISLMv2: Plain 2L-FFN + Pre-Norm varsayılan, HNetStage, ChunkRouter, CMTP, Kalıcı N-Stage CUDA Graph + In-Graph Sampling)
│   ├── jax_slm.py           # Sıfır Flax/Optax/Torch bağımlılıklı saf JAX/XLA v1.1 & v2 + JIT Prefill, jax.lax.cond/fori_loop Decode, Rowwise FP8, BF16 MoE & NVFP4 QAD + Baking
│   ├── ckpt_convert.py      # Kayıpsız çift yönlü JAX (.npz uint16-BF16 + fp4_qad) <-> PyTorch (.pt strict=True) çevirici
│   ├── data.py              # Ayrıştırılmış ByteSource (Memmap/Stream/TextFile) & lazy TorchBatchFeeder / JaxBatchFeeder
│   └── trainer.py           # Birleşik PyTorch/Triton & Saf JAX/XLA eğitim motoru (TrainConfig + train(), shard_map çoklu-TPU DP, --grad-accum, tam durum checkpoint/resume, canlı MoE loglama)
├── scripts/
│   ├── train_pretrain.py    # Tek birleşik pretraining CLI (--backend auto|torch|jax --model v1|v2 --grad-accum --jax-devices --fp8 --save-dir --resume)
│   └── train_fp4_qad.py     # BF16 Öğretmen -> NVFP4 E2M1 (Block=16) Öğrenci KL QAD damıtma (--backend auto|torch|jax)
├── tests/
│   ├── test_data.py         # ByteSource (Memmap/Stream/TextFile), Torch/JAX BatchFeeder ve ayrıştırılmış eğitim testleri
│   ├── test_kernels.py      # Triton kernel doğruluk, gradyan, BF16-SR ve hız testleri
│   ├── test_streaming_v2.py # PyTorch v2 Streaming Cache (1-Stage/2-Stage N-Stage CUDA Graph, GQA 4x KV, FP32/BF16/FP4 parite & hız)
│   ├── test_jax_parity.py   # JAX primitif, v1/v2 tam model, katlama, .npz<->.pt round-trip, grad_checkpoint, JIT streaming ve NVFP4 QAD testleri
│   └── test_jax_dp.py       # 8-cihazlı sanal JAX shard_map Data Parallel parite, checkpoint/resume ve katlama testleri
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

### Saf JAX / TPU v5e-8 & v6e (Flax / Optax / PyTorch Olmadan)

```python
import jax, jax.numpy as jnp
from tai_slm.jax_slm import JaxV2Config, init_jax_model, apply_jax_model, init_muon_hybrid_state, muon_hybrid_step, generate_jax

(params, state), cfg = init_jax_model("v2", JaxV2Config(seq_len=4096), jax.random.PRNGKey(42), dtype=jnp.bfloat16)
opt_state = init_muon_hybrid_state(params)
# XLA olay-güdümlü streaming üretim (jax.lax.cond):
out = generate_jax("v2", params, state, cfg, prompt_jnp, jax.random.PRNGKey(0), max_new_bytes=200)
```

### Özel Akış / HuggingFace Streaming'den Doğrudan Eğitim (Decoupled `ByteSource`)

```python
from tai_slm import HuggingFaceByteSource, StreamByteSource, TrainConfig, train

# 1) HuggingFace datasets streaming (her doküman sonuna otomatik EOS damgalama):
tr = HuggingFaceByteSource("roneneldan/TinyStories", split="train", text_field="text", eos_bytes=b"\x00", shuffle_buffer=2000)
va = HuggingFaceByteSource("roneneldan/TinyStories", split="validation", text_field="text", eos_bytes=b"\x00")
train(TrainConfig(backend="auto", model="v2", seq_len=4096, batch_size=4, steps=1000), train_source=tr, val_source=va)

# 2) Veya herhangi bir Python generator / JSONL / veritabanı akışı:
src = StreamByteSource(lambda: (row["text"] for row in my_stream), eos_bytes=b"\n\n\x00\n\n")
```

---

## Komutlar

```bash
# Doğrulama test paketleri
python3 tests/test_data.py
python3 tests/test_kernels.py
python3 tests/test_streaming_v2.py
python3 tests/test_jax_parity.py
python3 tests/test_jax_dp.py

# Pretraining (PyTorch/Triton CUDA Graph — varsayılan veya --backend torch; klasik 3->2 + SandwichNorm için: --fold --post-norm)
python3 scripts/train_pretrain.py --backend torch --model v2 --seq-len 4096 --batch-size 4 --steps 1200

# Ölçeklenmiş 2-Stage Pretraining (GQA + QK-Norm + Uzun RoPE/SWA + Derin Backbone + Activation Checkpointing + Rowwise FP8)
# Not: `--fp8 auto` SM >= 8.9 & TPU v6e+'da Rowwise FP8 (E4M3 Fwd / E5M2 Bwd) açar; TPU v5e ve RTX 3050'de BF16'da kalır; `--fp8 emulate` ile test edilebilir.
python3 scripts/train_pretrain.py --backend auto --model v2 --target-ratios 3.0,4.0 --d-local 256 --d-global 512 --n-heads 8 --n-kv-heads 2 --qk-norm --rope-theta 500000 --swa-window 64 --num-core-layers 2 --num-global-layers 4 --grad-checkpoint --moe-bias-lr 0.005 --moe-bias-cooldown 0.10 --fp8 auto

# Pretraining (Saf JAX/XLA — TPU v6e / GPU / CPU)
python3 scripts/train_pretrain.py --backend jax --model v2 --seq-len 4096 --batch-size 16 --steps 1500

# Kaggle TPU v5e-8 (8 Çekirdek Otomatik shard_map DP/FSDP + Saf BF16 + Resume + Canlı MoE Loglama; --batch-size 8'in katı olmalı)
python3 scripts/train_pretrain.py --backend jax --model v2 --seq-len 4096 --batch-size 16 --steps 10000 --fp8 auto --save-dir /kaggle/working/tai_slm_ckpt --save-every 500 --keep-last 3 --log-every 100 --resume auto

# Kaggle TPU v5e-8 Büyük Ölçek FSDP/ZeRO-3 (2-Stage H-Net + Blok-Bazlı FSDP + Sharded MoE Muon + GradCkpt; 128 GiB HBM havuzu)
python3 scripts/train_pretrain.py --backend jax --model v2 --jax-sharding fsdp --grad-checkpoint --target-ratios 3.0,4.0 --seq-len 4096 --batch-size 16 --grad-accum 4 --fp8 auto --save-dir /kaggle/working/tai_slm_fsdp --save-every 500 --resume auto

# Colab / Google Drive Kesintiye Dayanıklı Eğitim (Optimizer momentum + adım + veri imleci + canlı MoE dağılımı + metrics.jsonl)
python3 scripts/train_pretrain.py --backend auto --model v2 --seq-len 4096 --batch-size 8 --steps 10000 --save-dir /content/drive/MyDrive/tai_slm_ckpt --save-every 500 --keep-last 3 --log-every 100 --resume auto

# NVFP4 QAD Damıtma (4-Bit — PyTorch/Triton veya JAX/XLA --backend jax)
python3 scripts/train_fp4_qad.py --backend auto --ckpt tai_slm_v2_bf16_folded_4096b.pt --out tai_slm_v2_fp4_qad_4096b.pt --steps 250 --batch-size 4
python3 scripts/train_fp4_qad.py --backend jax --ckpt tai_slm_v2_bf16.npz --out tai_slm_v2_fp4_qad.npz --steps 250 --batch-size 4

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
| **TAI-SLM v2 (Varsayılan — Plain 2L-FFN + Saf Pre-Norm)** | **`5.22M`** | **`0.6449`** / **`0.93`** / **`1.91`** | **`40/40`** vs Slim (`t=-30.83`), CG Step: **`171.1k B/s`** (`95.75 ms`, **`803.1 MB`** Peak; öncesi `104.25 ms / 157.2k / 818.6 MB`) |
| **Ölçekli 2-Stage GQA `8:2`** (`B=2, L=4096` CG Step) | `29.38M` *(eğitim)* | — | `ck=F`: **`48.2k B/s`** (`169.95 ms`, **`905.2 MB`**) \| `ck=T`: **`42.4k B/s`** (`192.99 ms`, **`509.2 MB`**; öncesi `224.11 ms / 36.6k`) |
| **4-Bit NVFP4 QAD** *(v2 Varsayılan BF16 → FP4, `250` adım, **`33.2s`**)* | `5.22M` *(~`2.49 MB` FP4)* | **`0.6434`** / **`0.93`** / **`1.90`** | CUDA Graph + Chunked KL-CE: **`2.08x`** daha hızlı *(öncesi `69.0s`)*, **`908 MB` VRAM** *(öncesi `1210 MB`)* |

### 2. Event-Driven Streaming Cache Hızı (`use_cache=False` vs `use_cache=True` + Kalıcı N-Aşamalı CUDA Graph)
| Platform / Senaryo | Recompute (`False`) | **StreamCache (`True`)** | Hızlanma | Global Skip (`b_t=0`) |
| --- | ---: | ---: | ---: | :---: |
| **GPU RTX 3050** (`37B + 512B`, BF16 CUDA Graph) | `63.4 B/s` (`8.07s`) | **`1,877.1 B/s`** (`0.27s`) | **`29.6x`** | `%79.1` |
| **GPU RTX 3050** (`2048B + 512B`, BF16 CUDA Graph) | `92.3 B/s` (`5.55s`) | **`2,667.3 B/s`** (`0.19s`) | **`28.9x`** | `%76.5` *(öncesi `1,427.1 B/s`)* |
| **GPU RTX 3050** (`2048B + 512B`, **FP4-Baked** CUDA Graph) | — | **`2,893.7 B/s`** (`0.18s`) | **64/64 Parite** | `%82.4` *(öncesi `1,420.0 B/s`)* |
| **GPU RTX 3050 2-Stage** (`512B + 512B`, GQA `8:2` + QK-Norm + `2×Core/4×Glob`) | `50.0 B/s` | **`1,326.4 B/s`** *(FP4-CG: **`1,353.5 B/s`**)* | **`26.5x`** *(6.22x CG/Eager `213.4 B/s`)* | `64/64` Parite *(GQA KV: `4.00x` küçük)* |
| **CPU** (`512B + 128B`, PyTorch FP32) | `18.1 B/s` (`7.06s`) | **`339.5 B/s`** (`0.38s`) | **`18.7x`** | `%80.3` |
| **JAX CPU XLA** (`generate_jax` v2, `@jax.jit` prefill + `fori_loop`) | `1.0 B/s` | **`835.9 B/s`** (`64B` warm 1-St: **`5,993.2`**, 2-St GQA: **`4,168.5 B/s`**, FP4: `1,368.4 / 720.4 B/s`) | **`808.3x`** | *jit_prefill `5.04–9.10ms`, recompile=0* |

### 3. RTX 3050 (4 GB VRAM) Bağlam & Batch Ölçekleme (`train_pretrain` v2 BF16)
| Konfigürasyon (`B × L`) | Öncesi Peak VRAM | **Sonrası Peak VRAM** | Kazanım |
| --- | ---: | ---: | :---: |
| `B= 4, L= 4096` (`16K B/step`) | `1,188.7 MB` *(CG: `1229 MB`)* | **`867.9 MB`** *(CG: **`819 MB`**)* | **`-33.4%`** |
| `B= 8, L= 4096` (`32K B/step`) | `2,352.9 MB` | **`1,440.6 MB`** | **`-38.8%`** |
| `B=12, L= 4096` (`48K B/step`) | `3,514.1 MB` | **`2,018.0 MB`** | **`-42.6%`** |
| `B=16, L= 4096` (`64K B/step`) | OOM (`>4 GB`) | **`2,587.3 MB`** | **Sığdı** |
| `B= 4, L= 8192` (`32K B/step`) | `2,387.0 MB` | **`1,329.2 MB`** | **`-44.3%`** |
| `B= 8, L= 8192` (`64K B/step`) | OOM (`>4 GB`) | **`2,512.7 MB`** | **Sığdı** |
| `B= 2, L=16384` (`32K B/step`) | `2,524.1 MB` | **`1,392.2 MB`** | **`-44.8%`** |
| `B= 4, L=16384` (`64K B/step`) | OOM (`>4 GB`) | **`2,574.5 MB`** | **Sığdı** |

### 4. Activation Checkpointing (`--grad-checkpoint`, RTX 3050 BF16 Fwd+Bwd)
| Konfigürasyon | `grad_checkpoint=False` | **`grad_checkpoint=True`** | VRAM Tasarrufu |
| --- | ---: | ---: | :---: |
| Varsayılan `5.69M` (`B=4, L=8192`) | `1,201.2 MB` | **`376.8 MB`** | **`-68.6%`** *(0 grad farkı)* |
| Varsayılan `5.69M` (`B=4, L=16384`) | `2,371.8 MB` | **`727.1 MB`** | **`-69.3%`** |
| Derin 2-Stage GQA `8:2` `2×Core/4×Glob` (`B=2, L=8192`) | `2,939.3 MB` | **`860.4 MB`** | **`-70.7%`** |
