# TAI-SLM v2 Mimari Spesifikasyonu (Güncel & Kendi Kendine Yeterli Referans)

> **Özet:** **TAI-SLM v2**, tokenizer kullanmayan (`vocab = 256` ham UTF-8 byte akışı), **H-Net Dynamic Chunking** ile semantik sınırlarda dinamik sıkıştırma yapan, **2-Turlu Looped Sparse MoE (`8E Top-2 + Shared`)**, **Plain 2L-FFN + Saf Pre-Norm**, **Byte-MTP + Chunk-MTP**, **Olay-Güdümlü Rekürsif N-Aşamalı CUDA Graph Streaming (1-Stage: 3-aşama, 2-Stage: 5-aşama)**, **Opsiyonel GQA / QK-Norm / Uzun RoPE / Activation Checkpointing** ve **4-Bit NVFP4 E2M1 QAD** destekli tek-paketli (PyTorch/Triton + saf JAX/XLA) bir SLM mimarisidir.
>
> **Varsayılan Prototip Ölçeği (`d_local=192, d_global=256, d_expert=512, 8E Top-2`):**
> - **Eğitim:** `5,691,842` parametre (`10.86 MB` BF16)
> - **Inference:** `5,224,642` parametre (`Byte-MTP` & `Chunk-MTP` atılır) → **4-Bit NVFP4 dağıtım boyutu `~2.49 MB`**
> - **Aktif Hesaplama:** Byte başına ortalama **`~1.5M–2.0M` aktif parametre** (`b_t == 0` adımlarında Global Backbone tamamen atlanır; MoE uzmanlarının %75'i pasiftir).

---

## 1. Varsayılan Konfigürasyon (`TAISLMv2Config`) ve Aktif / Kapalı Özellikler

Bu tablo **şu an varsayılan olarak açık** olan mimariyi ve A/B testleriyle kapatılıp opsiyonel bırakılan eski v1.1 özelliklerini tek bakışta gösterir:

| Parametre / Özellik | Varsayılan | Durum | Açıklama |
| :--- | :---: | :---: | :--- |
| `vocab_size` | `256` | **Aktif** | Tokenizer yok; ham UTF-8 byte akışı (`0` = `<EOS>`). |
| `target_ratios` / `cap_factor` | `(4.0,)` / `1.5` | **Aktif** | 1-Stage H-Net dinamik sıkıştırma (~4 byte/chunk); 2-Stage için `(3.0, 4.0)`. |
| `ratio_loss_weight` | `0.03` | **Aktif** | H-Net sıkıştırma oranı denge kaybı ($F = 1/N^*$ hedefine oturunca türevi 0). |
| `local_layers` | `2` | **Aktif** | Encoder ve Decoder'da 2'şer adet `LocalConvBlock` (`GatedShortConv k=7 + Plain 2L-FFN`). |
| `num_loops` | `2` | **Aktif** | `Core` bloğu aynı ağırlıklarla 2 tur döner (`step_emb` + `Cooldown`). |
| `num_experts` / `top_k` | `8` / `2` | **Aktif** | `HierarchicalLoopedMoE`: 1 paylaşımlı uzman + 8 yönlendirilen uzman (Top-2). |
| `mtp_depth` | `3` | **Aktif** | **Byte-MTP:** `t+1` ana başlık + `t+2`, `t+3` yardımcı kayıp ($\lambda = 0.25$). Inference'ta atılır. |
| `chunk_mtp_weight` / `H` / `K` | `0.20` / `2` / `4` | **Aktif** | **Chunk-MTP (CMTP):** Her chunk'tan sonraki 2 chunk'ın ilk 4 byte'ına CE. Inference'ta atılır. |
| `use_foldable_ffn` (`--fold`) | **`False`** | **Kapalı (Eski)** | **Varsayılan: Baştan `Plain 2L-FFN`** (`W1 → SiLU → W_down`, tek-fazlı eğitim, `0` katlama hatası). Klasik `3→2` katlama sadece `--fold` ile açılır. |
| `use_post_norm` (`--post-norm`) | **`False`** | **Kapalı (Eski)** | **Varsayılan: Saf Pre-Norm.** Sandwich `Post-Norm` A/B testinde gereksiz bulunup kapatıldı (`+30%` hız, `-120 MB` VRAM, daha iyi FP4 PTQ). |
| `use_second_conv` | **`False`** | **Kapalı (Eski)** | `Core` içinde v1.1'deki 2. ShortConv kaldırıldı; tek `1×ShortConv (k=7)` varsayılan. |
| `use_cross_pass_gate` | **`False`** | **Kapalı (Eski)** | Turlar arası ekstra `cross_pass_gate` kaldırıldı; `step_emb` + residual akış yeterli. |
| `detach_moe_input` | **`False`** | **Kapalı (Eski)** | **Tam-`dX` MoE:** Uzmanlardan alt katmana tam gradyan (`dX`) akar (v1.1'de koparılmıştı). |
| `generate(..., use_cache=True)` | **`True`** | **Aktif** | Olay-güdümlü streaming cache + GPU'da otomatik N-Aşamalı rekürsif CUDA Graph (`cuda_graph=True`; 1-Stage: 3-graph, 2-Stage: 5-graph). |
| `n_kv_heads` (`--n-kv-heads`) | `None` (`=n_heads`) | **Opsiyonel** | Grouped-Query Attention KV kafa sayısı (`n_kv_heads \| n_heads`); `8:2` GQA ile Global KV-Cache **`4.00×`** küçülür. |
| `use_qk_norm` (`--qk-norm`) | `False` | **Opsiyonel** | Büyük ölçekte logit patlamasını önlemek için `HeadWiseGatedAttention` Q/K kafalarına `RMSNorm`. |
| `rope_theta` (`--rope-theta`) | `10000.0` | **Opsiyonel** | Uzun bağlam (`32K–256K`) için ayarlanabilir RoPE taban frekansı (ör. `500000.0`). |
| `swa_window` (`--swa-window`) | `32` | **Opsiyonel** | `LoopedCoreBlock` SWA pencere genişliği (PyTorch SWA mask / FlexAttention & JAX `local_window_size`). |
| `num_core_layers` / `num_global_layers` | `1` / `2` | **Opsiyonel** | `GlobalBackbone` derinlik ölçekleme (`Prelude` + `extra_preludes` + `Core` + `extra_cores` + `extra_postludes` + `Postlude`). |
| `moe_bias_lr` / `moe_bias_cooldown_frac` | `5e-3` / `0.10` | **Aktif** | Eğitimin son `%10`'unda MoE `bias_lr`'yi lineer `0.0`'a düşürür (`CUDA Graph` güvenli `bias_lr_t` tamponu). |
| `grad_checkpoint` (`--grad-checkpoint`) | `False` | **Opsiyonel** | Blok-seviyesi aktivasyon kontrol noktası (`LocalConvBlock`, `LoopedCoreBlock`, `GlobalSandwichBlock` — `use_reentrant=False` & `jax.checkpoint`). |
| `eos_id` (`--eos-id`) | `0` *(CLI)* / `None` *(API)* | **Eğitimde Aktif** | **EOS Intra-Document Masking & State Reset (`\x00`):** EOS sonrası ilk byte'ta `ChunkRouter` `p=1.0, b=True` zorlayarak `Causal EMA`'yı `%100` sıfırlar; `ShortConv (k=7)`, `Global Attention` ve `SWA` `doc_id` ile dokümanlar arası sızıntıyı `0.00`'a kilitler; `Main`/`Byte-MTP`/`Chunk-MTP` kayıpları doküman sınırını aşan hedefleri `-100` ile maskeler (`--eos-id -1` ile kapatılabilir). |
| `fp8` (`--fp8`) | `"auto"` | **Donanım-Algılamalı** | Rowwise FP8 eğitim (`E4M3` Fwd + `E5M2` Bwd): NVIDIA `SM >= 8.9` (`torch._scaled_mm`) ve TPU `v6e+` (`jax.lax.dot_general`) üzerinde otomatik aktif; TPU `v5e`, RTX 3050 (`SM 8.6`) ve CPU'da sıfır yükle `BF16` (`"off"`). `"emulate"` ile doğrulama yapılabilir. Hassas katmanlar (`byte_emb`, `lm_head`, `chunk_router`, `head_gate`, `moe.router`, `chunk_mtp_*`, `conv_w`, `RMSNorm`, `CausalEMA`, SDPA) BF16/FP32 kilitli kalır. |

---

## 2. Uçtan Uca Veri Akışı ve Tensör Şekilleri

```text
[Ham UTF-8 Byte Dizisi: idx (B, L), vocab = 256, Tokenizer YOK]
                                │
                                ▼  byte_emb: (256, d_local)
┌───────────────────────────────────────────────────────────────────────────┐
│ 1. LOCAL BYTE ENCODER  [O(1) Lokal State, 0 KV-Cache]                     │
│    2 × LocalConvBlock: Pre-RMSNorm -> GatedShortConv(k=7) + Residual      │
│                        Pre-RMSNorm -> Plain 2L-FFN (SiLU) + Residual      │
└───────────────────────────────────────────────────────────────────────────┘
                                │  h_enc: (B, L, d_local)
                                ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ 2. H-NET CHUNK ROUTER + ZERO-SYNC BOUNDED COMPACTION                      │
│    - Triton Fused CosineBoundary (FP32 norm, BF16/FP32 kilitli):          │
│        q_t = W_q h_t,  k_t = W_k h_t                                      │
│        p_t = 0.5 * (1 - cos(q_t, k_{t-1})),  p_0 = 1.0,  b_t = 1{p_t>=0.5}│
│    - Zero-Sync Sağ-Pad Paketleme (M_cap = align_64(ceil(L / N* * 1.5))):  │
│        (B, L, d_local) ─[scatter]─► (B, M_cap, d_local)                   │
│        ─[enc_to_inner: yalnızca M_cap token'da!]─► z_in: (B, M_cap, d_g)  │
└───────────────────────────────────────────────────────────────────────────┘
                                │  z_in: (B, M_cap, d_global), valid_mask: (B, M_cap)
                                ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ 3. GLOBAL BACKBONE  [Saf Pre-Norm + Plain 2L-FFN, Sadece 2 Global KV]     │
│    - Prelude  : Pre-Norm + HeadWise Gated Full Attn (Partial RoPE %50)    │
│                 + Pre-Norm + Plain 2L-FFN                       [KV #1]   │
│    - Core(T=2): Aynı ağırlıklarla 2 tur (t = 0, 1; + step_emb[t]):        │
│                 1) Pre-Norm + 1× GatedShortConv (k=7)                     │
│                 2) Pre-Norm + HeadWise Gated Dar SWA (pencere=32, %100 RoPE)│
│                 3) Pre-Norm + HierarchicalLoopedMoE (1 Shared + 8E Top-2, │
│                    Tam-dX, Aux-Loss-Free Dynamic Bias, Cooldown λ=0.4,    │
│                    Right-Pad Trash Bucket E ile %0 pad FLOP)              │
│    - Postlude : Pre-Norm + HeadWise Gated Full Attn (Partial RoPE %50)    │
│                 + Pre-Norm + Plain 2L-FFN                       [KV #2]   │
│    - global_out_norm (RMSNorm)                                            │
└───────────────────────────────────────────────────────────────────────────┘
                                │  o_inner: (B, M_cap, d_global)
                                ├──► [Yalnızca Eğitim] Chunk-MTP (CMTP, w=0.20, H=2, K=4)
                                ▼      Chunked Linear CE -> sonraki 2 chunk'ın ilk 4 byte'ı
┌───────────────────────────────────────────────────────────────────────────┐
│ 4. CAUSAL EMA SMOOTHING + STE CAUSAL UPSAMPLER                            │
│    - triton_causal_ema_scan (JAX: jax.lax.associative_scan, FP32 durum):  │
│        ō[0] = o[0],   ō[m] = P[m] * o[m] + (1 - P[m]) * ō[m-1]           │
│    - inner_to_dec: (B, M_cap, d_global) ─► (B, M_cap, d_local) [gather önü]│
│    - Zero-Sync Gather: her byte t en son geçerli sınırı m(t)'yi çeker     │
│    - h_dec,in[t] = W_res h_enc[t] + STE(c_t) * õ_loc[t]                   │
└───────────────────────────────────────────────────────────────────────────┘
                                │  (B, L, d_local) — Doğal %100 Causal
                                ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ 5. LOCAL BYTE DECODER + OUTPUT HEAD + BYTE-MTP                            │
│    2 × LocalConvBlock (GatedShortConv k=7 + Plain 2L-FFN) -> out_norm     │
│    - Ana Başlık (lm_head, BF16 kilitli): byte(t+1) [Chunked Linear CE]    │
│    - [Yalnızca Eğitim] Byte-MTP (λ=0.25): byte(t+2), byte(t+3)            │
└───────────────────────────────────────────────────────────────────────────┘
```

### Rekürsif Çok Kademeli Genişleme (`num_stages = 1 → 2`)
Aynı `HNetStage` sınıfı rekürsif çalışır. Varsayılan `target_ratios = (4.0,)` (`1-Stage`, ~BPE token çözünürlüğü). Büyük ölçeklerde (`500M–1.8B`) tek parametreyle `target_ratios = (3.0, 4.0)` (`2-Stage`, ~12× toplam sıkıştırma) açılabilir.

---

## 3. v1.1'den Miras Alınan Temel Yapı Taşları

v2, v1.1'in ([SPEC.md](SPEC.md)) yalnızca sabit 16-byte yamalamasını ve verimsiz bulunan fazlalıklarını (`3→2` katlama, `Post-Norm`, `conv2`, `cross_pass_gate`, `detach_moe_input`) çıkarır; çekirdek bileşenlerin tamamı v1.1'den miras alınır ve v2'de optimize edilmiş halleriyle kullanılır:

1. **Tokenizer'sız Ham Byte Akışı (`vocab = 256`):**
   - BPE/SentencePiece embedding tablosuna harcanan 10M–50M parametre sıfırlanır; neredeyse tüm ağırlıklar saf hesaplama kapasitesine gider. Türkçe gibi sondan eklemeli dillerde, kodda ve yazım hatalarında OOV/token parçalanması yaşanmaz.
2. **RMSNorm (`F.rms_norm`):**
   - Ortalama çıkarma ve bias olmadan kök-kare-ortalama normalizasyon; tüm katmanlarda **Saf Pre-Norm** düzeninde uygulanır.
3. **Head-Wise Gated Attention + Partial RoPE (`HeadWiseGatedAttention`):**
   - Her attention başlığı için girdiden öğrenilen skaler bir kapı üretilir: $g_h = \sigma(W_{\text{gate}} x)_h$, çıkış `out = attn_out * g`.
   - **Global Attention (`Prelude`, `Postlude`):** Yalnızca ilk `%50` head boyutuna RoPE uygulanır (*Partial RoPE*), kalan `%50` pozisyondan bağımsız anlamsal içerik taşır.
   - **Dar SWA (`Core`):** Yerel pencere (`window = 32` chunk) üzerinde `%100` RoPE uygulanır; GPU'da `S >= 128` iken `torch.compile(flex_attention)` blok-seyrek çekirdeği, JAX'ta `jax.nn.dot_product_attention(..., local_window_size=...)` çalışır.
4. **Nedensel Kapılı Kısa Konvolüsyon (`GatedShortConv`, `k = 7`):**
   - Girdi $x$ ikiye ayrılır (`v, gate = split(in_proj(x))`), `v` üzerinde $k=7$ derinlik-bazlı nedensel konvolüsyon alınır ve $\text{SiLU}(\text{gate})$ ile çarpılır.
   - Inference maliyeti $O(1)$ sabit 6-adımlık halka tamponudur (`0` KV-cache).
5. **2-Turlu Ağırlık Paylaşımlı Döngüsel Çekirdek (`LoopedCoreBlock`, `T = 2`):**
   - Aynı `Core` ağırlıkları her chunk için 2 kez çalıştırılır. Her turda öğrenilebilir `step_emb[t]` eklenerek katmanın hangi derinlikte olduğunu bilmesi sağlanır. Parametre sayısını artırmadan efektif derinliği 2×'e çıkarır.
6. **Hiyerarşik Döngüsel MoE (`HierarchicalLoopedMoE`, `8E Top-2 + 1 Shared`):**
   - **Shared Manager:** Her token'ın mutlaka geçtiği paylaşımlı bir Plain 2L-FFN uzmanı.
   - **Cosine Router (Zero-Cat):** Girdi $x$ ve `step_emb` ayrı projekte edilip ortak L2 normuyla kosinüs benzerliği hesaplanır (`log_scale` sıcaklığı ile `[1, 8]` aralığında ölçeklenir).
   - **DeepSeek-V4.1 Aux-Loss-Free Dynamic Bias:** Uzman yük dengesi için kayıp fonksiyonuna ceza eklenmez; her adım sonunda aşırı yüklenen uzmanın `expert_bias`'ı `-0.005`, az yüklenenin `+0.005` kaydırılır (`[-4, 4]` aralığında, FP32 kilitli).
   - **Cross-Loop Expert Cooldown ($\lambda = 0.4$):** 2. turda, 1. turda seçilen uzmanların router logit'lerinden $0.4 \cdot p^{(1)}$ düşülerek 2. turun farklı uzmanlara yönelmesi teşvik edilir.
7. **Byte-Level Multi-Token Prediction (`Byte-MTP`, `depth = 3`):**
   - Decoder çıkışında `t+1` ana kaybına ek olarak zincirli rezidüel projeksiyonlarla `t+2` ve `t+3` byte'ları tahmin edilir ($\lambda_{\text{mtp}} = 0.25$). Yalnızca eğitimde aktiftir; inference'ta tamamen atılır.
8. **`BF16SRMuonHybrid` Optimizer (Bit-Seviyesi Stochastic Rounding):**
   - Gizli 2D ağırlıklar ve 3D MoE uzmanları (`~%92` parametre): **Muon** (`BF16` Gram Newton-Schulz, `5` iterasyon, `~6 B/param` toplam statik VRAM: ağırlık + grad + momentum).
   - Embedding, `lm_head`, `chunk_mtp_head`, `router`, `chunk_router`, `head_gate`, `conv_w`, `norm` ve 1D parametreler: **`BF16SRAdamW`**.
   - Tüm FP32 → BF16 güncellemelerinde bit-seviyesi **Stochastic Rounding (SR)** uygulanarak küçük gradyanların BF16 hassasiyetinde yutulması (*swamping*) önlenir.
9. **4-Bit NVFP4 E2M1 Quantization-Aware Distillation (`train_fp4_qad.py --backend auto|torch|jax`):**
   - Donmuş BF16 öğretmen → NVFP4 E2M1 (`Block = 16`, BF16 ölçek, STE) öğrenci arasında Chunked KL Divergence + CE damıtma (PyTorch/Triton + saf JAX/XLA) ve inference öncesi tek seferlik ağırlık pişirme (*eval weight baking*: `_get_weight` / `bake_fp4_params_jax`).
   - **FP4 Dışı Bırakılan Hassas Katmanlar (BF16/FP32 Kilitli):** `byte_emb`, `step_emb`, `chunk_router` (`w_q, w_k`), `CausalEMA`, `expert_bias`, `lm_head`, `chunk_mtp_head`/`chunk_mtp_projs`, `conv_w` ve `RMSNorm`.

---

## 4. v2'ye Özgü Matematik ve Mekanizmalar

### 4.1. H-Net Dynamic Chunking Router ve `ratio_loss`
$$q_t = W_q h_t, \qquad k_t = W_k h_t \qquad (t = 0, \dots, L-1)$$
$$p_t = \frac{1}{2}\left(1 - \frac{q_t^\top k_{t-1}}{\|q_t\|_2 \|k_{t-1}\|_2 + \epsilon}\right) \in [0, 1], \qquad p_0 = 1.0, \qquad b_t = \mathbf{1}\{p_t \ge 0.5\}$$
$$\mathcal{L}_{\text{ratio}} = \frac{N^*}{N^* - 1}\Big((N^* - 1) F G + (1 - F)(1 - G)\Big), \qquad \mathcal{L}_{\text{toplam}} \mathrel{+}= 0.03 \cdot \mathcal{L}_{\text{ratio}}$$
Burada $F$ gerçek kesme oranı, $G$ ortalama olasılıktır. $F = 1/N^*$ hedefine ulaşıldığında $\partial \mathcal{L}_{\text{ratio}} / \partial G = 0$ olur ve ana görevle çekişme durur.

### 4.2. Zero-Sync Bounded Static-Capacity Compaction (`M_cap`) ve Sağ-Padding
CUDA Graph ve XLA (`@jax.jit`) uyumu için her kademede statik tavan kapasitesi tanımlanır:
$$M_{\text{cap}} = \operatorname{align}_{64}\!\left(\left\lceil \frac{L}{N^*} \cdot 1.5 \right\rceil\right)$$
- Geçerli sınır token'ları zero-sync `.scatter_()` ile `(B, M_cap, D)` tamponunun `0 .. M_b - 1` slotlarına sıkıştırılır; `M_b .. M_cap - 1` kuyruğu pad olur.
- **Sağ-Padding Nedensellik Garantisi:** Nedensel her işlem ($k \le m < M_b$) sağdaki pad slotlarına asla dokunmaz → Attention için özel 4D maske gerekmez, hızlı `is_causal=True` (Flash / FlexAttention) korunur.
- **Projeksiyon Sıralaması:** `enc_to_inner` (`d_local → d_global`) **scatter sonrasında** (yalnızca `M_cap` token üzerinde), `inner_to_dec` (`d_global → d_local`) **gather öncesinde** (yalnızca `M_cap` token üzerinde) çalışır (~%75 daha az projeksiyon FLOP'u).

### 4.3. Causal EMA Smoothing ve STE Upsampler
$$\bar{o}_0 = o_0, \qquad \bar{o}_m = P_m o_m + (1 - P_m) \bar{o}_{m-1} \qquad (\text{FP32 akümülatör})$$
$$c_t = b^{\text{val}}_t p_t + (1 - b^{\text{val}}_t)(1 - p_t), \qquad \operatorname{STE}(c_t) = c_t + \operatorname{stopgrad}(1 - c_t)$$
$$h_{\text{dec,in}}[t] = W_{\text{res}} h_{\text{enc}}[t] + \operatorname{STE}(c_t) \cdot \tilde{o}_{\text{loc}}[m(t)]$$
Triton'da birleşik `triton_causal_ema_scan` (adjoint backward ile), JAX'ta $O(\log M_{\text{cap}})$ paralel `jax.lax.associative_scan` kullanılır.

### 4.4. Byte-Grounded Chunk-Level MTP (`CMTP`, `w=0.20, H=2, K=4`)
`GlobalBackbone` çıkışındaki her chunk temsilinden, sonraki `H=2` chunk'ın (`m+1, m+2`) ilk `K=4` gerçek byte'ı tahmin edilir (`ignore_index = -100` ile pad slotları maskelenir). Yerel `W_res` kısayolunun arkasına saklanmayı önleyen doğrudan *deep supervision* sağlar; inference'ta tamamen atıldığı için maliyeti `0`'dır.

---

## 5. Kernel, VRAM ve Streaming Inference Optimizasyonları

| Alan | PyTorch / Triton ([kernels.py](tai_slm/kernels.py), [model_v2.py](tai_slm/model_v2.py)) | Saf JAX / XLA ([jax_slm.py](tai_slm/jax_slm.py)) |
| :--- | :--- | :--- |
| **Sparse MoE** | Coalesced `dW` + **Right-Pad Trash Bucket `E`** (`valid_mask=False` → %0 FLOP) + **`triton_moe_step_single`** (`B=1,S=1` GEMV) | `jax.lax.ragged_dot` + **Right-Pad Trash Bucket `E`** (`%0` pad FLOP) + **`_moe_step_single_jax`** (`Zero-Cat` + yerel BF16 `einsum` → FP32 akümülatör) |
| **ShortConv (`k=7`)** | Zero-copy strided Fwd/Bwd + `SPLIT_S=256` paralel `dW` + **`triton_shortconv_step_inplace`** (ring kaydırma+conv+SiLU) | Tek çağrı `jax.lax.conv_general_dilated` + `valid_len` sıfır-senkron halka dilimi |
| **Plain 2L-FFN** | `triton_plain_2l_ffn` (SiLU backward recompute, `h1` saklanmaz) | `jax.checkpoint(..., dots_with_no_batch_dims_saveable)` (`grad_checkpoint` & inference'ta `use_ffn_remat=False`) |
| **ChunkRouter** | `triton_cosine_boundary_prob` (birleşik FP32 kosinüs norm) + `torch.where` Zero-Sync compaction | FP32 vektörel kosinüs + saf XLA zero-sync prefill compaction + ortak `build_rope_cache` |
| **MoE Router** | Zero-Cat `[W_x, W_s]` ayrımı (`2*D` kopya yok) | Zero-Cat `[W_x, W_s]` ayrımı (`jax_hierarchical_moe` & `_moe_step_single_jax`) |
| **CE & MTP Kayıpları** | `chunked_linear_cross_entropy` (`return_logits=False`, tam `(B,L,256)` yok) | `chunked_linear_ce_jax` & `chunked_kl_ce_loss_jax` (`jax.lax.scan` + `jax.checkpoint`) |
| **4-Bit NVFP4 E2M1 QAD** | `triton_fp4_fakequant` (`Block=16`, STE) + eval weight baking (`QADLinear`/`MoE`) | **`jax_fp4_e2m1_fakequant`** (`Block=16`, `custom_vjp` STE) + **`bake_fp4_params_jax`** + **`fp4_qad_train_step_jax`** (`AdamW+SR`) |
| **Rowwise FP8 Eğitim (`--fp8`)** | `detect_torch_fp8_mode` + `fp8_rowwise_linear` (`torch._scaled_mm`, `E4M3×E4M3` Fwd / `E5M2×E4M3` Bwd, Hopper/Blackwell rowwise, Ada tensorwise fallback, `SM < 8.9` otomatik `off`, CUDA Graph uyumlu) | `detect_jax_fp8_mode` + `fp8_rowwise_linear_jax` (`custom_vjp` + `jax.lax.dot_general` FP32 akümülatör, TPU `v6e+` & `SM >= 8.9` otomatik aktif; TPU `v5e` saf BF16, `grad_checkpoint` uyumlu) |
| **Optimizer** | Multi-tensor pointer-array `BF16SRAdamW` + şekil-gruplu batched `BF16SRMuonHybrid` | Şekil-gruplu toplu `zeropower_via_newtonschulz5_jax` + `adamw_sr_step_jax` + bit-seviyesi SR |
| **Eğitim Döngüsü** | Tek/Çift CUDA Graph (`--grad-accum` destekli `graph_micro` + `graph_opt`, `bias_lr_t` cooldown) | Tek `@jax.jit(donate_argnums=(0,1,2))` + çoklu-çip **`jax.shard_map` DP & Blok-Bazlı FSDP/ZeRO-3** (`--jax-devices`, `--jax-sharding auto\|dp\|fsdp`, sharded MoE Muon, `--grad-accum` `scan` + çok-çekirdekli `all_expert_loads`) |
| **Activation Checkpointing** | Blok-seviyesi doğrudan `torch_ckpt(blk, ...)` (`use_reentrant=False`, lambda closure yok) | Modül-düzeyi `_jax_local_conv_block_ckpt` + `jax.checkpoint` (çift-remat yok) |
| **GQA, QK-Norm & Attention** | **`triton_qkv_qk_norm_rope`** (BSHD Fwd+Bwd, `pos_offset` CG, `BLOCK_S=64`) + **`triton_head_gate_transpose`** + `SDPA`/`flex_attention(..., enable_gqa=True)` (`Attn 1.28–1.32×`, `SWA 1.72×`) | `jax.nn.dot_product_attention` sıfır-kopya BSHD GQA + Q/K `RMSNorm` + ortak `rope_cos/sin` |
| **Streaming Inference** | **Kalıcı Sınırlı N-Aşamalı CUDA Graph (`_stream_cg_cache`, max 2)** + **Graf-İçi Örnekleme (in-graph sampling + Gumbel RNG)** + **sıfır-kopya decode** + Eval Weight Baking | **Sıfır-Sync `@jax.jit` `prefill_v2_jax` (`_JAX_PREFILL_CACHE`)** + **`jax.lax.cond`** + **`jax.lax.fori_loop` bucketed decode (`_JAX_GEN_SCAN_CACHE`)** + `fp4_qad=True` weight baking |

---

## 6. Paket Mimarisi ve Ayrıştırılmış Veri Katmanı

`tai_slm/` paketi hem `pip install -e .` ([pyproject.toml](pyproject.toml)) hem de doğrudan klasör kopyalama (`cp -r tai_slm /hedef/`) ile çalışır; Torch-only ve JAX-only ortamlarda lazy import kullanır:

* **Veri Kaynağı & Besleyici Ayrımı ([tai_slm/data.py](tai_slm/data.py)):**
  - **Kaynaklar (`ByteSource` — saf Python/NumPy):** `MemmapByteSource`, `StreamByteSource` (çok-byte'lı `eos_bytes` damgalama), `TextFileByteSource` (dosya-sınırı EOS), `HuggingFaceByteSource` (lazy `datasets` streaming + epoch shuffle + EOS damgalama).
  - **Besleyiciler (`BatchFeeder`):** `TorchBatchFeeder` (pinned `uint8` halka tamponu + CUDA Event) ve `JaxBatchFeeder` (`jax.device_put` + opsiyonel `NamedSharding` DP dağıtımı + `grad_accum`).
* **Birleşik Eğitim Motoru ([tai_slm/trainer.py](tai_slm/trainer.py) & [scripts/train_pretrain.py](scripts/train_pretrain.py)):**
  - Tek API (`TrainConfig` + `train(cfg, train_source=..., val_source=...)`) ve tek CLI (`--backend auto|torch|jax --model v1|v2 --grad-accum N --jax-devices N`, opsiyonel `--hf-dataset` & `--eos-bytes`).
  - **Çoklu-Çip JAX/TPU `shard_map` DP & Blok-Bazlı FSDP/ZeRO-3 (`--jax-devices`, `--jax-sharding auto|dp|fsdp`):** `jax.devices() > 1` olduğunda (ör. Kaggle **TPU v5e-8** `8` çekirdek, `128 GiB` toplam HBM) küçük modellerde (`<100M`) saf DP, büyük modellerde (`>=100M` veya `--jax-sharding fsdp`) otomatik **Blok-Bazlı FSDP/ZeRO-3** açılır: parametrelerin ve optimizer durumunun `>%99.8`'i (`W1`/`W2` uzmanları + 2D ağırlıklar) 8 çipe paylaştırılır, her blok `jax.checkpoint` içinde yerel `all_gather` + otomatik `psum_scatter` ile çalışır ve MoE Muon Newton-Schulz her çipte kendi uzman diliminde `8×` hızlı yürütülür.
  - **Colab / Drive Güvenli Tam Durum Checkpointing & Canlı MoE Loglama (`--save-dir`, `--save-every`, `--keep-last`, `--resume auto|<yol>`, `--log-every`):** Model ağırlıklarıyla birlikte Muon `buf` + AdamW `m`/`v` (FP32 korumalı) durumlarını, adım sayacını, katlama durumunu (`folded`), MoE `expert_bias`/`last_expert_load`, RNG durumlarını ve veri imlecini (`Memmap`/`Stream`/`HuggingFace` `skip`) atomik (`.tmp` + `fsync` + `os.replace`) yazar ve rotasyonla saklar; her log adımında çekirdek bazlı uzman yük yüzdeleri, dengesizlik oranı (`max/ideal`), Shannon entropisi (`H`), ölü uzman sayısı ve bias aralığı yazdırılır + `<save-dir>/metrics.jsonl` dosyasına eklenir.
* **Çift Yönlü Checkpoint Çevirici ([tai_slm/ckpt_convert.py](tai_slm/ckpt_convert.py)):**
  - JAX `.npz` (`uint16` ham BF16 bitleri + `fp4_qad` meta) ↔ PyTorch `.pt` (`strict=True`, `w_diff = 0.0`).
* **4-Bit QAD Damıtma ([scripts/train_fp4_qad.py](scripts/train_fp4_qad.py)):**
  - PyTorch/Triton (`CUDA Graph` + chunked KL-CE) ve Saf JAX/XLA (`--backend auto|torch|jax`) NVFP4 E2M1 damıtma.

---

## 7. Ölçülen RTX 3050 (4 GB VRAM) Doğrulama Sonuçları

| Ölçüm (Varsayılan `5.69M` / Infer `5.22M` v2) | Sonuç |
| :--- | :--- |
| **Pretrain Hızı & VRAM (`B=4, L=4096`, CUDA Graph)** | **`171.1k B/s`** (`95.75 ms/step`, **`803.1 MB`** Peak VRAM; öncesi `104.25 ms / 157.2k B/s / 818.6 MB`) |
| **Ölçekli 2-Stage GQA `8:2` CG (`B=2, L=4096`)** | `ck=F`: **`48.2k B/s`** (`169.95 ms/step`, **`905.2 MB`**; öncesi `189.07 ms / 43.3k / 1,172.5 MB`) \| `ck=T`: **`42.4k B/s`** (`192.99 ms/step`, **`509.2 MB`**; öncesi `224.11 ms / 36.6k`) |
| **Bağlam Ölçekleme Tavanı (4 GB VRAM)** | `B=4, L=8192`: **`1,329 MB`** \| `B=4, L=16384`: **`2,575 MB`** |
| **Model Boyutu Ölçekleme Tavanı (Checkpointing YOK)** | `19.1M (4×4K)`: `1,248 MB` (`76.4k B/s`) \| `101.5M (2×4K, GA=8)`: `1,525 MB` (`38.8k B/s`) \| Max sığan: **`254.4M`** (`3,335 MB`, OOM: `~275M`) |
| **10K Adım Eğitim (`B=4, L=8192`, `328M B` = `%8.5` TinyStories, `35 dk`)** | **`ValLoss = 0.4765` (`BPB 0.69`, `PPL 1.61`)**, `155.1k B/s`, `1,357 MB` VRAM, MoE yükleri `[12.1 .. 13.3%]`, `LoopDiff = 0.422` |
| **FP4 QAD (`250` adım, `4096B` / `8192B`)** | `4096B`: **`33.2s`**, `908 MB` VRAM \| `8192B`: **`65.4s`**, `1,470 MB` VRAM (`~2.49 MB` 4-bit, `+0.0106 BPB` held-out fark) |
| **GPU 3-Aşamalı CUDA Graph Streaming (`2048B + 512B`)** | **BF16: `2,667.3 B/s`** (`28.9×` vs recompute `92.3 B/s`; `37B+512B`: `1,877.1 B/s`) \| **FP4-Baked: `2,893.7 B/s`** (`64/64` greedy parite; öncesi `1,427.1 / 1,420.0 B/s`) |
| **GPU 2-Stage N-Stage CUDA Graph Streaming (`512B + 512B`, GQA `8:2`, `2×Core/4×Glob`)** | **BF16: `1,326.4 B/s`** (`6.22×` vs Eager `213.4 B/s`, `26.5×` vs Recompute `50.0 B/s`; öncesi `838.3 B/s`) \| **FP4-CG: `1,353.5 B/s`** *(öncesi `942.1 B/s`)* \| **GQA KV Cache: `4.00×` küçük (`104.0 KB` vs `416.0 KB`)** |
| **JAX CPU XLA `generate_jax` (`@jax.jit` prefill + `fori_loop`)** | `48B`: **`835.9 B/s`** (`0.06s`, **`808.3×`** vs Recompute `1.0 B/s`) \| `64B (2B warmup)`: 1-Stage FP32 **`1,123.5 B/s`** (warm **`5,993.2 B/s`**, `jit_prefill 5.04ms`), 2-Stage GQA FP32 **`2,790.9 B/s`** (warm **`4,168.5 B/s`**, `jit_prefill 9.10ms`), BF16+FP4 Baked **`1,368.4 / 720.4 B/s`** |
| **`--grad-checkpoint` Peak VRAM Azalması (BF16 Fwd+Bwd)** | `5.69M (B=4, L=8192)`: **`1,201.2 → 376.8 MB` (`-68.6%`)** \| `5.69M (B=4, L=16384)`: **`2,371.8 → 727.1 MB` (`-69.3%`)** \| `Deep GQA 2xCore/4xGlob (B=2, L=8192)`: **`2,939.3 → 860.4 MB` (`-70.7%`)** |

---

## 8. Yapılacaklar (Gelecek Yol Haritası)

- [x] **Opsiyonel GQA (`n_kv_heads`) Desteği (PyTorch & JAX):**
  - `HeadWiseGatedAttention` ve `jax_head_wise_gated_attention` içine `n_kv_heads: Optional[int] = None` (varsayılan `n_heads` → geriye %100 uyumlu MHA; `--n-kv-heads` ile `4:1 GQA`) eklendi (`F.scaled_dot_product_attention(..., enable_gqa=True)`, `flex_attention(..., enable_gqa=True)` ve `jax.nn.dot_product_attention` sıfır-kopya GQA + `4.00×` Global KV-Cache küçültme doğrulandı).
- [x] **2-Stage CUDA Graph Streaming & Büyük Ölçek 2-Stage Optimizasyonu (PyTorch & JAX):**
  - `TAISLMv2.generate_stream` keyfi N kademeli rekürsif CUDA Graph yakalama/replay (`g_encs`, `g_backbone`, `g_decs` → 2-Stage için 5-graph) yapısına geçirildi (`64/64` greedy birebir parite, Eager'a göre `4.52×` hızlanma); JAX tarafında `generate_jax` en iç `m_cap` ve `4096B` 2-Stage JIT ileri/geri geçişleri doğrulandı.
- [x] **Büyük Ölçek (`300M–2B`, `32K–256K` Bağlam) Stabilite & Kapasite Yükseltmeleri (Tek-Cihaz):**
  - **QK-RMSNorm (`--qk-norm`):** `HeadWiseGatedAttention` / `jax_head_wise_gated_attention` içinde Q ve K'ye hafif `RMSNorm`.
  - **Konfigüre Edilebilir `rope_theta` (`--rope-theta 10000 → 500000/1M`):** Uzun bağlamda RoPE taban frekansı ölçekleme.
  - **Konfigüre Edilebilir `swa_window` (`--swa-window`) & `GlobalBackbone` Derinliği (`--num-core-layers`, `--num-global-layers`):** `Prelude`/`Postlude` `2 → 4+` Global Attention ve çoklu `LoopedCoreBlock` desteği (`extra_preludes`/`extra_cores`/`extra_postludes`, varsayılan anahtarlar korunarak).
  - **MoE `bias_lr` Cooldown (`--moe-bias-lr`, `--moe-bias-cooldown`):** Eğitimin son `%10`'unda `bias_lr: 0.005 → 0.0` lineer düşüş (CUDA Graph güvenli `bias_lr_t` tamponu + JAX çok-çekirdekli `all_expert_loads`).
  - **Blok-Seviyesi Activation Checkpointing (`--grad-checkpoint`):** `LocalConvBlock` / `LoopedCoreBlock` / `GlobalSandwichBlock` başına `use_reentrant=False` ve `jax.checkpoint` (RTX 3050'de `0.00` gradyan farkıyla **`-%68.6..-%70.7`** VRAM azalması).
- [x] **Çoklu-Çip JAX/TPU Data Parallel (`shard_map`):**
  - `jax.shard_map` + `NamedSharding` + `donate_argnums=(0, 1, 2)` ile Kaggle TPU v5e-8 (`8×` çip) ve çoklu-cihaz JAX eğitim/değerlendirme desteği (`--jax-devices`).
- [ ] **PyTorch FSDP2 & YaRN Bağlam Ekstrapolasyonu:**
  - Çoklu GPU için PyTorch FSDP2 ve `256K+` ekstrapolasyon için YaRN frekans ölçekleme.
- [ ] **Multimodal Enjeksiyon (`prefix_embeds` → `GlobalBackbone`):**
  - `GlobalBackbone` girişine opsiyonel `prefix_embeds: (B, P_mm, d_global)` desteği eklenerek byte-level `LocalEncoder`'ı hiç yormadan doğrudan semantik chunk düzeyine görsel/ses token'ları enjekte edilecek.
  - Dondurulmuş hazır bir encoder (**Görüntü:** `SigLIP` / `MobileCLIP`; **Ses:** `Whisper-tiny` encoder) + hafif 2-katmanlı MLP projektör (`d_enc → d_global`, `~0.5M` param) ile iki aşamalı hizalama:
    1. **Stage-1 (Projektör Hizalama):** Encoder ve `TAI-SLM v2` dondurulur, yalnızca MLP köprü açık HF streaming setleriyle (`LLaVA-Pretrain`, `the_cauldron`, `pixmo-cap`, `librispeech_asr` / `common_voice` / `fleurs`) hizalanır.
    2. **Stage-2 (Uçtan Uca İnce Ayar):** `TAI-SLM v2` açılarak VQA / captioning / ASR ince ayarı yapılır.
- [ ] **`llama.cpp` Fork & GGUF Dağıtımı (Büyük Ölçek — ör. `1.8B-A0.4B`):**
  - `convert_tai_to_gguf.py` (`vocab=256` ham byte + `Q4_K`/`MXFP4` kuantizasyon) ve `LLM_ARCH_TAI_SLM_V2` desteği.
  - `llama_memory_hybrid` (ShortConv + EMA + `prev_k` recurrent state + SWA/Full KV Cache) ve `b_t == 0` olay-güdümlü `GlobalBackbone` atlamalı 2-aşamalı prefill / 3-aşamalı decode (`llama-cli`, `llama-server`, Ollama uyumu).
- [ ] **Deneysel: NoPE KV-Cache Habituation / Merging ("Gına" Mekanizması):**
  - `Prelude` / `Postlude` Global KV-Cache'inin `%50` RoPE'suz (NoPE) anahtar yarısında yüksek kosinüs benzerlikli (`cos > τ`) tekrarlayan chunk'ları yeni slot açmadan EMA/ağırlıklı ortalama ile birleştirme ve tekrar sönümlemesi (anti-dilution, uzun bağlam belleği sıkıştırma ve CoT düşünme döngülerini kırma deneyi).
