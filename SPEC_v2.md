# TAI-SLM v2 Mimari Spesifikasyonu (H-Net Dynamic Chunking)

> **Hedef:** Sabit 16-byte yamalamanın kayma duyarlılığı (*shift sensitivity*) ve 15 byte'a varan bayat global bağlam sınırını ortadan kaldırmak; veri verimliliğini (özellikle Türkçe gibi sondan eklemeli dillerde ve kodda) ve inference hızını üst seviyeye çıkarırken **v1.1**'in KV-cache verimli, CUDA Graph uyumlu ve 4-bit (FP4) dağıtıma hazır çekirdeğini korumak.

---

## 1. Üst Düzey Mimari Özeti ve v1.1 ile İlişki

* **v1.1 korunur:** Sabit 16-byte patch'li [SPEC.md](SPEC.md) ve `tai_slm/model.py` olduğu gibi köşede kalır; v2 için doğrudan A/B referansı görevi görür.
* **Tek paket, seçilebilir sürüm:** v2 ayrı bir kütüphaneye bölünmez; mevcut kopyala-yapıştır `tai_slm/` paketi içinde `build_model("v1" | "v2", ...)` ve `--model v1|v2` seçicisiyle çalışır.

```text
[Ham UTF-8 Byte Akışı (B, S), vocab = 256, Tokenizer YOK]
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 1. LOCAL BYTE ENCODER (Causal, d_local, O(1) Lokal State)   │
│    - 2 × [GatedShortConv (k=7) + FoldableFFN (3→2)]         │
│    - Sıfır yerel KV-Cache; keskin morfolojik sınır temsili  │
└─────────────────────────────────────────────────────────────┘
                            │ h_enc: (B, S, d_local)
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. DYNAMIC CHUNKING ROUTER + BOUNDED COMPACTION             │
│    - q_t = W_q h_t, k_t = W_k h_t (BF16/FP32 kilitli)       │
│    - p_t = 0.5 * (1 - cos(q_t, k_{t-1})), p_0 = 1.0         │
│    - b_t = 1{p_t >= 0.5}  +  H-Net ratio_loss (λ = 0.03)    │
│    - Zero-Sync Sağdan Pad'li Paketleme: (B, S) ──► (B, M_cap)│
└─────────────────────────────────────────────────────────────┘
                            │ z_in: (B, M_cap, d_global)
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. GLOBAL BACKBONE (v1.1 DNA'sı — Sadece 2 Global KV-Cache) │
│    - Prelude  : Head-Wise Gated Global Attn + Partial RoPE  │
│                 + FoldableFFN (3→2)                         │
│    - Core(T=2): 1×ShortConv(k=7) + Dar SWA                    │
│                 + 8E Top-2 Tam-dX MoE (Aux-Loss-Free Bias   │
│                 + Cross-Loop Cooldown λ=0.4, pad maskeli)   │
│    - Postlude : Head-Wise Gated Global Attn + Partial RoPE  │
│                 + FoldableFFN (3→2)                         │
└─────────────────────────────────────────────────────────────┘
                            │ o: (B, M_cap, d_global)
                            ├──► [Eğitimlik] Chunk-MTP (CMTP, w=0.20, H=2, K=4)
                            ▼      sonraki 2 chunk'ın ilk 4 byte'ına CE
┌─────────────────────────────────────────────────────────────┐
│ 4. CAUSAL EMA SMOOTHING + STE CAUSAL UPSAMPLER              │
│    - triton_causal_ema_scan (FP32 kümülatif akümülatör):    │
│      ō[m] = P[m] * o[m] + (1 - P[m]) * ō[m-1]             │
│    - Zero-Sync Gather: her byte t son sınırı m(t)'yi çeker  │
│    - h_dec,in[t] = W_res h_enc[t] + STE(c_t) * W_up õ[t]    │
└─────────────────────────────────────────────────────────────┘
                            │ (B, S, d_local) — Doğal %100 Causal!
                            ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. LOCAL BYTE DECODER + BYTE-MTP                            │
│    - 2 × [GatedShortConv (k=7) + FoldableFFN (3→2)]         │
│    - Ana Başlık: byte(t+1) | MTP: byte(t+2), byte(t+3)      │
└─────────────────────────────────────────────────────────────┘
```

### Rekürsif Çok Kademeli Genişleme (`num_stages = 1` → `2`)
* Varsayılan **`num_stages = 1`** (`target_ratios = (4.0,)` — yaklaşık BPE token çözünürlüğü, ~4× dizi sıkıştırma).
* Aynı `HNetStage` sınıfı rekürsif yazılır; büyük eğitimlerde (ör. 500M–1.4B) tek konfigürasyon parametresiyle `num_stages = 2` açılabilir:
  ```text
  Byte (S) ─► [HNetStage 1 (N1≈3)] ─► Ara Kavram/Kök-Ek (M_cap1) ─► [HNetStage 2 (N2≈4)] ─► Global Backbone (M_cap2 ≈ S/12)
  ```

---

## 2. Temel Tasarım Kararları ve Kesin Matematik

### 2.1. H-Net Dynamic Chunking Router (`BF16/FP32` Kilitli)
Sınır kararları ardışık nedensel byte temsilleri arasındaki anlamsal kırılmaya (kosinüs uzaklığına) göre uçtan uca öğrenilir:
$$q_t = W_q h_t, \qquad k_t = W_k h_t \qquad (t = 0, \dots, S-1)$$
$$p_t = \frac{1}{2}\left(1 - \frac{q_t^\top k_{t-1}}{\|q_t\|_2 \|k_{t-1}\|_2 + \epsilon}\right) \in [0, 1], \qquad p_0 = 1.0$$
$$b_t = \mathbf{1}\{p_t \ge 0.5\}, \qquad b_0 = 1$$

* **Neden Causal Shift (`G[p-1] -> Patch p`) Kalkıyor?** v1.1'deki 16-byte havuzlama patch içindeki gelecek byte'lara baktığı için 1 patch geri kaydırılmak zorundaydı ve 15. byte hâlâ 15 byte önceki global vektörü kullanıyordu. v2'de her chunk vektörü yalnızca sınır pozisyonundaki causal $h_t$'den projekte edilir ($z_m = W_{\text{enc}\to\text{glob}} h_{t_m}$); beklenmedik bir kök/ek/token başladığı anda $b_t = 1$ tetiklenir ve Global Backbone **sıfır gecikmeyle o byte'ta** güncellenir.
* **Hassasiyet Kuralı:** $W_q, W_k$ sığ kosinüs yönlendiricisidir; MoE `router` gibi FP4 QAD dışı bırakılır ve norm hesapları FP32'de yapılır.

### 2.2. Zero-Sync Bounded Static-Capacity Compaction (`M_cap`) ve Sağ-Padding Kanıtı
Ham dinamik parçalama farklı satırlarda farklı uzunluklar (*ragged tensor*) üreterek **CUDA Graph** ve **XLA (`@jax.jit`)** derlemesini bozar. v2 bunu derleme zamanında sabit tavan kapasiteyle çözer:
$$M_{\text{cap}} = \operatorname{align}_{64}\!\left(\left\lceil \frac{S}{N^*} \cdot 1.5 \right\rceil\right)$$
*(Örn. $S = 512, N^* = 4.0 \Rightarrow M_{\text{cap}} = 192$; GPU Tensor Core ve TPU v6e MXU için 64/128 katına hizalı.)*

1. **Zero-Sync Sıkıştırma:**
   * `chunk_idx = torch.cumsum(b, dim=1) - 1`
   * `valid_b = b & (chunk_idx < M_cap)` *(taşma güvenlik kilidi; `ratio_loss` altında pratikte tetiklenmez)*
   * `chunk_idx_clamped = chunk_idx.clamp(max=M_cap - 1)`
   * Her satırdaki gerçek chunk sayısı `M_b = valid_b.sum(dim=1)` olmak üzere seçilen $h_t$ ve $p_t$ vektörleri **sıfır host-sync `.scatter_()`** ile `(B, M_cap, D)` tamponunun **`0 .. M_b - 1`** indekslerine dizilir; `M_b .. M_cap - 1` kuyruğu pad olur (`valid_mask = arange(M_cap) < M_b[:, None]`).
   * İleri projeksiyonda (ve yalnızca `b_0 = 1` gereği her satırda en az 1 geçerli chunk garantiliyken), `valid_b == 0` pozisyonları maskelenerek tek bir geçersiz `slot 0` ezilmesinin önüne geçilir; bunun için `dst = where(valid_b, chunk_idx_clamped, M_cap)` ile boyutu `(B, M_cap + 1, ...)` olan geçici tampona yazılıp `[:, :M_cap]` dilimlenir (sıfır dallanma, sıfır sync).
2. **Sağ-Padding Nedensellik Kanıtı:**
   * Herhangi bir gerçek chunk $m < M_b$ için nedensellik gereği erişilen tüm indisler $k \le m < M_b$ şartını sağlar.
   * Bu nedenle **hiçbir gerçek chunk asla sağ kuyruktaki pad'e dokunmaz:**
     * **Global Attention (Prelude/Postlude) ve Dar SWA:** Özel 4D pad maskesi gerekmez; hızlı `is_causal=True` (FlashAttention) yolu %100 korunur.
     * **`GatedShortConv (k=7)` ve Causal EMA Scan:** Yalnızca geriye ($k \le m$) baktığı için sıfır pad sızıntısı olur.
     * **Sparse MoE:** `_accum_load` sayımı `valid_mask` ile ağırlıklandırılır (pad slotlar router yük istatistiğini kirletmez) ve sağ kuyruktaki pad slotlar upsampler tarafından hiç `gather` edilmediği için **tam sıfır (`0`) gradyan** alır; istenirse `valid_mask == 0` slotlarında `topk_ids = -1` verilerek Triton kernel'ı içinde hesaplama da doğrudan atlanır.
   * Sonuç: Her adım birebir sabit `(B, M_cap, d_global)` şekilleriyle akarak **2-Fazlı CUDA Graph** ve ilerideki **JAX `@jax.jit`** için sıfır şekil değişikliği garantiler.

### 2.3. Causal EMA Smoothing Module (`triton_causal_ema_scan`) ve STE Upsampler
Ayrık sınır seçimi ($b_t \in \{0, 1\}$) üzerinden gradyan akıtabilmek için H-Net Smoothing Module nedensel bir EMA taraması uygular:
$$\bar{o}_0 = o_0, \qquad \bar{o}_m = P_m o_m + (1 - P_m) \bar{o}_{m-1} \qquad (m = 1, \dots, M_{\text{cap}}-1)$$
* **Triton Adjoint Backward Formülleri (`triton_causal_ema_scan`):**
  İç akümülatör $\bar{o}_m$ kesinlikle **FP32**'de yürütülür; ileri geçişte ara skalerleri/durumları tekrar hesaplamak veya saklamak minimum bellekle yapılır:
  $$r_{M_{\text{cap}}-1} = \bar{g}_{M_{\text{cap}}-1}, \qquad r_m = \bar{g}_m + (1 - P_{m+1}) r_{m+1}$$
  $$\frac{\partial \mathcal{L}}{\partial o_m} = P_m r_m, \qquad \frac{\partial \mathcal{L}}{\partial P_m} = \begin{cases} 0, & m = 0 \\ \sum_{d} r_{m,d}\left(o_{m,d} - \bar{o}_{m-1,d}\right), & m \ge 1 \end{cases}$$
* **Zero-Sync Gather ve STE Residual Birleştirme:**
  * Her byte $t$, o ana kadarki en son geçerli chunk indeksini alır: $m(t) = \operatorname{cumsum}(b^{\text{val}})_t - 1$, $\tilde{o}_t = \bar{o}_{m(t)}$.
  * Sınır güven skoru: $c_t = b^{\text{val}}_t p_t + (1 - b^{\text{val}}_t)(1 - p_t)$,
  $$\operatorname{STE}(c_t) = c_t + \operatorname{stopgrad}(1 - c_t)$$
  $$h_{\text{dec,in}}[t] = W_{\text{res}} h_{\text{enc}}[t] + \operatorname{STE}(c_t) \cdot W_{\text{up}} \tilde{o}_t$$
  *(Klasik `b_t == 0` aralarında bile `STE(c_t)` ve `P_m` üzerinden hem $W_q, W_k$'ya hem Global Backbone'a pürüzsüz gradyan akar.)*

### 2.4. H-Net `ratio_loss` (Seçenek A — Neden `boundary_bias` Yerine Bu?)
$$\mathcal{L}_{\text{ratio}} = \frac{N^*}{N^* - 1}\Big((N^* - 1) F G + (1 - F)(1 - G)\Big), \qquad \mathcal{L}_{\text{toplam}} \mathrel{+}= \lambda_{\text{ratio}} \mathcal{L}_{\text{ratio}} \quad (\lambda_{\text{ratio}} = 0.03)$$
Burada $F = \frac{1}{B S}\sum_{b,t} b^{\text{val}}_{b,t}$ gerçek kesme oranı, $G = \frac{1}{B S}\sum_{b,t} p_{b,t}$ sürekli ortalama olasılıktır. $G$ üzerindeki türevi:
$$\frac{\partial \mathcal{L}_{\text{ratio}}}{\partial G} = \frac{N^*}{N^* - 1}\big(N^* F - 1\big)$$
* **MoE `expert_bias` ile Temel Fark:** MoE'de her token mutlaka sabit Top-2 uzman seçer (`softmax` kaydırmaya duyarsızdır); bu yüzden DeepSeek-tarzı gradyansız `expert_bias` yeterlidir. H-Net'te ise ana CE kaybı Global Backbone'u daha sık çalıştırmak ($p_t \to 1.0$) ister; gradyansız bias kullanmak $p_t \to 1.0$'a yığılmaya yol açıp $(1 - P_m) \to 0$ nedeniyle Smoothing EMA'yı kapatır. H-Net `ratio_loss` ise $F = 1/N^*$ hedefine oturulduğu anda türevi kendiliğinden `0` olarak ana görevle çekişmeyi keser ve aynı anda $M_{\text{cap}}$ taşmasını da önler.

### 2.5. Local Byte Encoder & Decoder (`2× GatedShortConv (k=7)` + `FoldableFFN`)
* Mevcut autotuned `triton_gated_shortconv` kernel'ını doğrudan yeniden kullanır.
* Yerel dikkat penceresi (`Local SWA`) ve yerel KV-cache bulundurmaz; inference bellek maliyeti $O(1)$ sabit konvolüsyon geçmişidir (`6` byte halka tamponu) ve yerel n-gram geçişleri H-Net kosinüs router'ına daha keskin morfolojik/kod sınırları üretir.

### 2.6. Korunan v1.1 Çekirdeği, Gecikmeli `3 → 2` Katlama ve Byte-MTP
* **Global Backbone:** v1.1 tabanlı sadeleştirilmiş omurga — `Prelude` (`1. Global KV`) → `2-Tur Looped Core` (`1× ShortConv (k=7) + Dar SWA (pencere=32, 0 Global KV) + 8E Top-2 Tam-dX MoE [Aux-Loss-Free Bias + Cooldown λ=0.4]`; `conv2`, `cross_pass_gate` ve `detach_input=True` v2'de kaldırılmıştır) → `Postlude` (`2. Global KV`).
* **Gecikmeli `3 → 2` Fiziksel Katlama Çizelgesi:** H-Net router'ı ilk adımdan itibaren sınırları oturturken FFN katlaması hareketli hedefe dönüşmesin diye anneal çizelgesi geciktirilir:
  * `%0 – %40` adım: $\alpha = 1.0$ (sınır keşif dönemi)
  * `%40 – %85` adım: kosinüs iniş ($\alpha: 1.0 \to 0.0$)
  * `%85` ($\alpha = 0.0$ anı): fiziksel `fold_all()` + `rebuild_params` + 25 adımlık LR mini-warmup + 2. Faz CUDA Graph yakalaması
  * `%85 – %100` adım: tamamen katlanmış 2-katmanlı model üzerinde ince ayar
* **Byte-MTP:** Local Decoder çıkışında `byte(t+1)` ana kaybına ek olarak `byte(t+2)` ve `byte(t+3)` yardımcı başlıkları korunur ($\lambda_{\text{mtp}} = 0.25$, inference'ta sıfır maliyetle atılır).
* **Byte-Grounded Chunk-Level MTP (CMTP — Varsayılan `w=0.20, H=2, K=4`):** `GlobalBackbone` çıkışındaki ($o_{\text{inner}}[:, m]$) her chunk temsilinden, aynı zero-sync `dst` scatter indeksiyle paketlenen **sonraki `H=2` chunk'ın (`m+1`, `m+2`) ilk `K=4` gerçek byte'ı** Cross-Entropy ile tahmin edilir (pad slotları maskelenir). Yerel `enc_res(h)` artık kısayolunun arkasına saklanmayı önleyen doğrudan *deep supervision* sağlar ve 2-turlu MoE çekirdeğinin (`Core(T=2)`) erken/uzun menzilli uzmanlaşmasını artırır; **inference'ta tamamen atıldığı için ek parametre veya FLOP maliyeti `0`'dır.**

---

## 3. Hassasiyet, Optimizer, FP4 QAD Kırmızı Çizgileri ve Inference

### 3.1. `BF16SRMuonHybrid` Parametre Ayrımı
* **Muon (`4 B/param`, Newton-Schulz BF16 + Bit-Level SR):** Encoder/Decoder/Backbone içindeki tüm gizli 2D ağırlıklar (`chunk_mtp_projs` kare projeksiyonları dahil) ve 3D MoE uzmanları (`W1, W2`).
* **`BF16SRAdamW` (`8 B/param`, SR=ON):** `adam_keywords` listesine **`chunk_router`** ve **`chunk_mtp_head`** eklenir — yani `emb`, `lm_head`, `chunk_mtp_head`, `router`, `chunk_router` (`W_q, W_k`), `head_gate`, `conv_w`, `norm` ve tüm 1D/skalerler AdamW ile güncellenir.

### 3.2. FP4 QAD (NVFP4 E2M1, Block=16) Kırmızı Çizgileri
* **Daima BF16/FP32 Kilitli (Düz `nn.Linear`, `enable_fp4_qad` Dışı):**
  1. `chunk_router` (`W_q, W_k`) ve Smoothing EMA taraması
  2. MoE `router` (`gate`) ve `expert_bias`
  3. `lm_head`, `chunk_mtp_head` (yalnızca eğitimlik) ve `RMSNorm` ölçekleri
* **FP4 E2M1 Quantized (`QADLinear` + MoE `W1, W2`):** Local Encoder/Decoder FFN & Conv projeksiyonları, `W_res` / `W_up`, `Prelude` / `Postlude` / `Core` lineer ve uzman katmanları.

### 3.3. Olay-Güdümlü Akışkan Inference (Event-Driven Streaming)
Autoregressive byte üretiminde her yeni gelen byte için:
* **`b_t == 0` (chunk içi devam byte'ı):** **Global Backbone hiç çalıştırılmaz.** Yalnızca Local Encoder (`ShortConv` state güncellemesi), sabit `o_smooth` ile decoder birleştirmesi ve Local Decoder ilerler (~10×–20× daha düşük global FLOP).
* **`b_t == 1` (yeni anlamsal sınır):** Global Backbone tek adım çalıştırılır (`2` Global KV-Cache 1 slot ilerler), tek adımda $\bar{o}_{\text{yeni}} = p_t o_{\text{yeni}} + (1 - p_t)\bar{o}_{\text{eski}}$ güncellenir ve Decoder yeni temsille devam eder.

---

## 4. Ölçek Tablosu

| Parametre | RTX 3050 Prototip (1-Stage, ~7M) | Hedef SLM 1-Stage (~150M–300M) | Büyük 2-Stage / TPU v6e Hazır (~500M–1.4B) |
| :--- | :---: | :---: | :---: |
| `num_stages` / `target_ratios` | `1` / `(4.0,)` | `1` / `(4.5,)` | **`2` / `(3.0, 4.0)`** (~12×) |
| `seq_len` (byte) | 512 | 4096 – 8192 | 8192 – 16384 |
| `M_cap` (`align_64` / `align_128`) | `192` | `1408` – `2752` | Stage1: ~`4096` / Stage2: ~`1024` |
| `d_local` / `d_global` | `192` / `256` *(veya TPU için 256/512)* | `512` / `768` | **`512` / `1024`–`1536`** *(128/256 MXU katı)* |
| `d_expert` / `MoE` | `512` / `8E Top-2 + 1 Shared` | `1536` / `8–16E Top-2 + 1 Shared` | `2048–3072` / `8–16E Top-2 + 1 Shared` |
| Local Encoder / Decoder | `2× GatedShortConv (k=7) + FoldableFFN` | `2× GatedShortConv (k=7) + FoldableFFN` | Stage başına `2× GatedShortConv (k=7)` |
| Global Backbone (`T=2`) | `Prelude + 2×Core + Postlude` (2 KV) | `Prelude + 2×Core + Postlude` (2 KV) | `Prelude + 2×Core + Postlude` (2 KV) |
| `3 → 2` Fold Çizelgesi | `%40–85` anneal → `%85` fold | `%40–85` anneal → `%85` fold | `%40–85` anneal → `%85` fold |
| Sıkıştırma & Dengeleme | H-Net `ratio_loss (0.03)` + Aux-Loss-Free MoE | H-Net `ratio_loss (0.03)` + Aux-Loss-Free MoE | Kademe başına `ratio_loss` + Aux-Loss-Free MoE |
| Pretrain / Deploy | `BF16+SR MuonHybrid` / `FP4 QAD` | `BF16+SR MuonHybrid` / `FP4 QAD` | `BF16+SR (TPU XLA)` / `FP4 QAD` |

---

## 5. Birleşik Paket Yapısı ve Uygulama Yol Haritası

### Paket Düzeni (Mevcut `tai_slm/` İçinde)
* `tai_slm/model.py` *(dokunulmaz — v1.1 16-Byte BLT referansı)*
* `tai_slm/kernels.py` *(ekleme: `triton_causal_ema_scan` Fwd+Bwd + `split_muon_adam_params` içine `chunk_router` kuralı)*
* `tai_slm/model_v2.py` *(yeni — `TAISLMv2Config`, `TAISLMv2`, rekürsif `HNetStage`, `ChunkRouter`, `LocalConvBlock`)*
* `tai_slm/__init__.py` *(ekleme: `TAISLMv2`, `TAISLMv2Config`, `build_model("v1" | "v2", ...)`, `triton_causal_ema_scan`)*
* `scripts/train_pretrain.py` & `scripts/train_fp4_qad.py` *(`--model v1|v2` ve v2 için gecikmeli `%40–85` fold desteği)*

### İki Aşamalı Geliştirme Planı
1. **Aşama 1 — PyTorch + Triton + RTX 3050 Doğrulaması (Öncelikli):**
   * Autotuned `triton_causal_ema_scan` (Fwd+Bwd) + birim testleri ([tests/test_kernels.py](tests/test_kernels.py)).
   * `tai_slm/model_v2.py` (`1-Stage` + rekürsif `2-Stage` hazır), katı nedensellik testi (`pos` sonrası müdahale öncesi logit'i `0.00e+00` değiştirmemeli), `torch.cuda.set_sync_debug_mode("error")` zero-sync testi, 2-fazlı CUDA Graph & `3 → 2` katlama doğrulaması.
   * Aynı veri ve parametre bütçesinde **v1.1 vs v2 A/B testi** (TinyStories + morfolojik/Türkçe/kod testi) ve FP4 QAD uyumluluk testi.
2. **Aşama 2 — JAX (`v6e-1 TPU`) Portu:**
   * v2'nin sabit `(B, M_cap, D)` şekilleri değişmeden **128/256 MXU hizalamasıyla** `@jax.jit`'e taşınır.
   * Triton kernel'larının JAX karşılıkları: `triton_sparse_moe` → **`jax.lax.ragged_dot`** (+ `stop_gradient`), `triton_causal_ema_scan` → **`jax.lax.associative_scan`** (paralel log-derinlikli $O(\log M_{\text{cap}})$ tarama!), `BF16SRMuonHybrid` → `jax.lax.bitcast_convert_type` + `jax.random.bits`.
   * TPU v6e'de eğitilen ağırlıkların lokal RTX 3050 / edge cihazlarda PyTorch `tai_slm` (`v1` veya `v2`) ile doğrudan çalışması ve FP4 QAD'a alınabilmesi için iki yönlü checkpoint çevirici eklenir.
