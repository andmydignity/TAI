# TAI-SLM v1.1 (Proto-Library)

Az token bütçesiyle yüksek verimlilik, minimum KV-cache maliyeti ve 4-bit (FP4) dağıtım için tasarlanmış **16-Byte BLT + Hiyerarşik 2-Tur Looped Sparse MoE + `3→2` Eğitim İçi Matris Katlama** kütüphanesi.

## Dizin Yapısı

```text
TAI/
├── tai_slm/                 # Doğrudan kopyalanabilir bağımsız proto-library paketi
│   ├── __init__.py          # Temiz public API exportları
│   ├── kernels.py           # Autotuned Triton kernelleri (Sparse MoE, ShortConv, FP4 E2M1, BF16-SR AdamW/Muon)
│   ├── model.py             # TAISLMConfig, TAISLM, FoldableFFN, HeadWiseGatedAttention, HierarchicalLoopedMoE
│   └── data.py              # Sıfır-RAM memmap yükleyici & pinned uint8 AsyncMemmapPrefetcher
├── scripts/
│   ├── train_pretrain.py    # 2-Fazlı CUDA Graph + Eğitim İçi Katlama (alpha==0.0) pretraining
│   └── train_fp4_qad.py     # BF16 Öğretmen -> 4-Bit FP4 Öğrenci QAD damıtma
├── tests/
│   └── test_kernels.py      # Tüm Triton kernel doğruluk & hız testleri
└── SPEC.md                  # Mimari spesifikasyon (v1.1)
```

## Başka Projede Kullanım (Kopyala-Yapıştır Proto-Library)

`tai_slm/` paketi yalnızca göreli importlar kullanır; kurulum gerektirmez:

```bash
cp -r tai_slm /hedef/proje/
```

```python
import torch
from tai_slm import TAISLM, TAISLMConfig, BF16SRMuonHybrid, split_muon_adam_params

cfg = TAISLMConfig(seq_len=512, patch_size=16)
model = TAISLM(cfg).to(device="cuda", dtype=torch.bfloat16)

muon_p, adam_p = split_muon_adam_params(model)
opt = BF16SRMuonHybrid(muon_p, adam_p, lr=8e-3, adam_lr=2.5e-3, use_sr=True)

# ... eğitim döngüsü sonunda (alpha == 0.0 anında):
model.fold_all()             # 3 -> 2 kesin matris katlama
model.enable_fp4_qad(True)   # FP4 E2M1 (Block=16) + STE QAD modu
```

## Komutlar

```bash
# Triton kernel doğrulama & benchmark
python3 tests/test_kernels.py

# Pretraining (CUDA Graph + eğitim içi katlama)
python3 scripts/train_pretrain.py --steps 1500 --patch-size 16

# FP4 QAD damıtma
python3 scripts/train_fp4_qad.py --ckpt tai_slm_bf16_folded.pt --steps 250
```
