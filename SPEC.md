# TAI-SLM Mimari Spesifikasyonu (v1.1)

> **Hedef:** Az token bütçesiyle yüksek zekâ (**yüksek token verimliliği**), minimum KV-cache maliyeti, yüksek inference hızı ve 4-bit (FP4) dağıtım için tasarlanmış **Hiyerarşik Looped Sparse MoE + 16-Byte BLT** dil modeli spesifikasyonu.

---

## 1. Üst Düzey Mimari Özeti

```text
[Ham UTF-8 Byte Akışı (vocab=256, Tokenizer YOK)]
                      │
                      ▼
┌───────────────────────────────────────────────────────────┐
│ 1. LOCAL BYTE ENCODER (16-Byte Patching)                  │
│    - 2 × Lokal Causal Byte Bloğu + pozisyonlu havuzlama   │
│    - S byte ──► P = S / 16 adet Global Patch Latenti      │
└───────────────────────────────────────────────────────────┘
                      │
                      ▼
┌───────────────────────────────────────────────────────────┐
│ 2. PRELUDE (Loop Dışı — 1 Geçiş, 1. Global KV-Cache)      │
│    - Global Attention (Head-Wise Gated + Partial RoPE)    │
│    - Dense FFN (3→2 Matris Katlamalı, MoE/Hash YOK)       │
└───────────────────────────────────────────────────────────┘
                      │
                      ▼
┌───────────────────────────────────────────────────────────┐
│ 3. LOOPED CORE (T_train = 2, T_infer = 2 — Sabit 2 Tur)   │
│    - Token-Mixer (3 Katmanlı Core Bloğu, Global Attn YOK):│
│      [Gated ShortConv (k=7) → ShortConv (k=7) → Dar SWA]  │
│      (2 tur × 3 katman = 6 etkili katman, 0 Global KV!)   │
│    - Cross-Pass Message Gate (Inkling-2-Mini tarzı)       │
│    - Channel-Mixer (Hiyerarşik Triton Sparse MoE):        │
│      • Shared Manager (3→2 Matris Katlamalı, temiz hat)   │
│      • 8 Routed Experts, Top-2 (detach_input=True, dX=0)  │
│      • Aux-Loss-Free Dynamic Bias (DeepSeek-V4.1)         │
│      • Cross-Loop Expert Cooldown (λ_cool = 0.3–0.5)      │
│    - DFA-B YOK, DeepSup YOK (T=2 + MTP varken gereksiz)   │
└───────────────────────────────────────────────────────────┘
                      │
                      ▼
┌───────────────────────────────────────────────────────────┐
│ 4. POSTLUDE (Loop Dışı — 1 Geçiş, 2. Global KV-Cache)     │
│    - Global Attention (Head-Wise Gated + Partial RoPE)    │
│    - Dense FFN (3→2 Matris Katlamalı)                     │
└───────────────────────────────────────────────────────────┘
                      │ (Causal Shift: G[p-1] ──► Patch p)
                      ▼
┌───────────────────────────────────────────────────────────┐
│ 5. LOCAL BYTE DECODER + BYTE-MTP                          │
│    - 2 × Lokal Causal Byte Bloğu (G[p-1] + byte temsili)  │
│    - Ana Başlık: byte(t+1)                                │
│    - MTP Başlıkları: byte(t+2), byte(t+3) (eğitimde)      │
└───────────────────────────────────────────────────────────┘
```

**Toplam Etkili Global Derinlik:** `1 (Prelude) + 2 × 3 (Looped Core) + 1 (Postlude) = 8 etkili katman`, uzun bağlamda büyüyen **yalnızca 2 Global KV-Cache**!

---

## 2. Temel Tasarım Kararları ve Gerekçeleri

### 2.1. 16-Byte BLT (Byte Latent Transformer) + Sıfır Tokenizer
* **Giriş:** Ham UTF-8 byte (`vocab_size = 256`).
* **Patch Boyutu:** `patch_size = 16` byte — Global Core'da **16× dizi sıkıştırma** ve **256× dikkat tasarrufu** sağlar (TinyStories deneyinde 8-byte'a kıyasla yalnızca `+0.02 BPB` farkla **+%27.5 hız** ve **-87 MB VRAM** kazancı doğrulandığı için varsayılan seçilmiştir).
* **Sıfır Veri Sızıntısı (Causal Shift):** Patch $p$ içindeki byte'lar tahmin edilirken Local Decoder yalnızca bir önceki patch'e kadar olan global temsili ($G[p-1]$) görür ($p=0$ için öğrenilebilir `BOS_patch`).

### 2.2. KV-Cache Verimli Hibrit Dikkat + Sabit 2-Tur Loop (`T = 2`)
* **Loop Sayısı:** `T_train = 2`, `T_infer = 2` (eğitim ve çıkarım derinliği birebir aynı).
* **Looped Core (Token-Mixer):** `[Gated ShortConv (k=7) → Gated ShortConv (k=7) → Dar SWA (pencere=32 patch = 512 byte)]`.
  * İçeride Global Attention bulunmadığı için uzun bağlamda büyüyen KV-cache **loop sayısıyla çarpılmaz**.
  * 2. turda **Cross-Pass Message Gate** ile 1. turun çıktısından kapılı artık mesaj alınır.
* **Prelude & Postlude (Loop Dışı):** Yalnızca burada **Global Attention** yer alır; **Head-Wise Gated Attention** (outlier bastırma, FP4 dostu) + **Partial RoPE** + **Sandwich Normalization** kullanır.
* **DeepSup Neden Yok?** `T = 2` gibi kısa bir döngüde `Shared Manager` gradyanı 1. tura zaten temiz taşır; DeepSup eklemek 1. turun gizli planlama özgürlüğünü kısıtlar ve Local Decoder'ı gereksiz 2× çalıştırır. Yoğun eğitim sinyali işini **Byte-MTP** üstlenir.

### 2.3. Hiyerarşik Sorumluluk Blokları ve `3 → 2` Matris Katlama
* **Sorumluluk İzolasyonu (`detach`):**
  * Bloklar arasında **tek bir temiz global gradyan hattı** (`Shared Manager`) akar.
  * Routed Expert'ler girdiyi `detach` eder (`dX = 0`); seyrek MoE gradyan gürültüsü alt katmanlara taşınmaz ve Triton backward kernel'ında `dX` hesaplaması tamamen atlanır.
  * Blok-bazlı yerel auxiliary loss gerekmez.
* **FFN İçi `3 → 2` Kesin Matris Katlama (DFA-B YOK):**
  * Deneysel tarama (`K=2..6`) sonucunda `K=3` altın nokta çıkmıştır (`EffRank` çökmesi olmadan en yüksek genelleme); `DFA-B` katlamada gürültü eklediği için kapalıdır.
  * Dense FFN'ler (Prelude, Postlude, Shared Manager; opsiyonel flag ile Routed Expert'ler) eğitimde 3 katmanlı (`W1 → SiLU → W2 → act_anneal → W3`) başlar:
    $$\text{act\_anneal}(z) = \alpha \cdot \text{SiLU}(z) + (1 - \alpha) \cdot z$$
  * Çizelge: İlk %25 adım $\alpha = 1.0$, %25–%80 kosinüs iniş ($\alpha: 1 \to 0$).
  * **Eğitim İçi Fiziksel Katlama (`alpha == 0.0` tetikleyicisi):** $\alpha = 0.0$ olduğu adımda `fold_all()` anında tetiklenerek $W_{\text{down}} = W_3 W_2$ ($b_{\text{down}} = W_3 b_2 + b_3$) ile kesin 2 katmanlı yapıya geçilir; hayatta kalan parametrelerin optimizer state'leri (`rebuild_params`) korunur ve yeni `w_down_folded` matrisleri için 25 adımlık LR mini-warmup uygulanır. Eğitimin kalan kısmı (%80–%100) doğrudan katlanmış 2 katmanlı model üzerinde ince ayar yaparak katlama kaynaklı ufak BF16 yuvarlama farkını telafi eder.

### 2.4. MoE Yönlendirme (DeepSeek-V4.1 + Cross-Loop Cooldown)
* **Uzman Yapısı:** Sadece `Looped Core` içinde **8 Routed Expert (Top-2)** + **1 Shared Manager** (Prelude/Postlude sade Dense FFN — gereksiz Hash Routing karmaşıklığı yok).
* **Auxiliary-Loss-Free Load Balancing (DeepSeek-V4.1):**
  * Loss fonksiyonuna yük dengeleme cezası **eklenmez**.
  * Her uzman için gradyan almayan `bias[e]` tutulur ve her adım sonunda **iki turun toplam yüküne göre** güncellenir (aşırı yüklenene $-\gamma$, az yüklenene $+\gamma$).
  * Router logit'lerinde adaptif sıcaklık (temperature) kullanılır.
* **Cross-Loop Expert Cooldown (Önceki Turda Kullanılan Uzmana Nerf):**
  * 2. turda (`t = 1`), 1. turda seçilen uzmanlara yumuşak bir ceza uygulanır:
    $$\text{logits}_{t=1}[e] \leftarrow \text{logits}_{t=1}[e] - \lambda_{\text{cool}} \cdot p_{t=0}[e], \quad \lambda_{\text{cool}} \in [0.3, 0.5]$$
  * Hafif tutulan $\lambda_{\text{cool}}$, `Dynamic Bias` ile çekişmeden 2. turda farklı uzman keşfini teşvik eder.

### 2.5. Byte-Seviyesi Multi-Token Prediction (MTP)
* Yalnızca **Local Byte Decoder** ucunda uygulanır (patch seviyesinde sürekli vektör çelişkisi yok):
  * Ana başlık `byte(t+1)`, hafif MTP projeksiyon başlıkları `byte(t+2)` ve `byte(t+3)` tahmin eder:
    $$\mathcal{L}_{\text{toplam}} = \mathcal{L}_{\text{main}}(t+1) + \lambda_{\text{mtp}} \sum_{k=2}^{3} \mathcal{L}_{\text{mtp}}(t+k)$$
  * Inference'ta MTP başlıkları atılabilir (sıfır ek maliyet) veya spekülatif hızlandırma için kullanılabilir.

---

## 3. Hassasiyet, Eğitim ve FP4 QAD Boru Hattı

### Aşama 1: Pretraining — Native BF16 Master Weights + Stochastic Rounding Muon Hybrid
* **Master Weights:** Tüm parametreler doğrudan **`torch.bfloat16`** (2 byte/param, FP32 master kopyası yok).
* **Varsayılan Optimizer (`BF16SRMuonHybrid`):**
  * **2D gizli ağırlıklar + 3D MoE uzmanları (`W1, W2`):** Batched BF16 Tensor Core Newton-Schulz Muon + Triton Bit-Seviyesi Stochastic Rounding (**toplam sadece 4 B/param!**).
  * **Embedding / LM Head / Router / Norm / 1D:** Triton **`BF16SRAdamW`** (BF16+SR momentum + FP32 varyans, 8 B/param).
* **Eğitim İçi Katlama:** `alpha == 0.0` olduğu adımda `fold_all()` anında tetiklenir, kalan parametrelerin optimizer state'leri (`rebuild_params`) korunur, yeni `w_down_folded` matrisleri için 25 adımlık LR mini-warmup uygulanır ve eğitimin kalan kısmı (%80–%100) doğrudan 2-katmanlı katlanmış model üzerinde ince ayar yapar.

### Aşama 2: Post-Training — FP4 QAD (Quantization-Aware Distillation)
Katlama sonrası model 4-bit (FP4 / NVFP4 / MXFP4) dağıtım için QAD aşamasına alınır:
1. **Öğretmen (Teacher):** Katlanmış, dondurulmuş **BF16** model.
2. **Öğrenci (Student):** Aynı ağırlıkların **FP4 E2M1 + blok-bazlı microscaling (blok=16)** fake-quantized (STE) kopyası.
3. **Kayıp Fonksiyonu:**
   $$\mathcal{L}_{\text{QAD}} = (1 - \beta) \cdot \text{CE}(y, \hat{y}_{\text{FP4}}) + \beta \cdot T^2 \cdot \text{KL}\!\left(\text{softmax}\!\left(\frac{z_{\text{BF16}}}{T}\right) \,\Big\|\, \text{softmax}\!\left(\frac{z_{\text{FP4}}}{T}\right)\right)$$
   * **Head-Wise Gated Attention + Sandwich Norm** outlier'ları baştan bastırdığı için FP4 QAD kalite kaybı minimumda kalır.

---

## 4. Ölçek Tablosu

| Parametre | RTX 3050 Prototip (~6M–8M) | Hedef SLM (~150M–300M) |
| :--- | :---: | :---: |
| `patch_size` (BLT) | 16 byte | 16 byte |
| `seq_len` (byte) | 512 byte (32 patch) | 4096 byte (256 patch) |
| `d_local` / `d_global` | 192 / 256 | 512 / 768 |
| `num_loops` (Train & Infer) | **2** | **2** |
| Core Token-Mixer | `2× ShortConv (k=7) + 1× SWA` | `2× ShortConv (k=7) + 1× SWA` |
| Global Attention | Sadece Prelude + Postlude (2 KV) | Sadece Prelude + Postlude (2 KV) |
| MoE (Looped Core) | 8 Expert Top-2 + 1 Shared | 8–16 Expert Top-2 + 1 Shared |
| Load Balancing | Aux-Loss-Free Bias + Cooldown (`0.4`) | Aux-Loss-Free Bias + Cooldown (`0.4`) |
| Matris Katlama | `3 → 2` (Dense/Shared, opsiyonel Expert) | `3 → 2` (Dense/Shared, opsiyonel Expert) |
| MTP | Byte-seviyesi (`t+1, t+2, t+3`) | Byte-seviyesi (`t+1, t+2, t+3`) |
| Pretrain / Deploy Dtype | BF16 + SR / FP4 QAD | BF16 + SR / FP4 QAD |

---

## 5. Uygulama Yol Haritası & Paket Yapısı
1. `tai_slm/` *(bağımsız kopyala-yapıştır proto-library)*:
   * `tai_slm/kernels.py`: Autotuned, sıfır-sync & CUDA-Graph uyumlu Triton Sparse MoE (Fwd+Bwd, `detach`), Gated ShortConv (`k=7`), Blockwise FP4 E2M1 (`Block=16`, STE), `BF16SRAdamW` ve `BF16SRMuonHybrid`.
   * `tai_slm/model.py`: `TAISLMConfig` + `TAISLM` (16-Byte BLT + Head-Wise Gated Global Attn / Partial RoPE Prelude & Postlude + 2-Tur Looped Core + Hiyerarşik MoE + `3 → 2` Matris Katlama + Byte-MTP).
   * `tai_slm/data.py`: `load_memmap_bytes`, `get_batch` (pinned `uint8`) ve `AsyncMemmapPrefetcher`.
2. `scripts/train_pretrain.py`: 2-fazlı CUDA Graph pretraining + `alpha == 0.0` eğitim içi fiziksel `fold_all()` + state koruyan `rebuild_params`.
3. `scripts/train_fp4_qad.py`: Dondurulmuş BF16 öğretmen → FP4 öğrenci QAD eğitimi ve BF16 vs. FP4 kıyaslaması.
4. `tests/test_kernels.py`: Tüm Triton kernel doğrulama ve hız testleri.
