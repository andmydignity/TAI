import math
from dataclasses import dataclass, asdict
import torch
import torch.nn as nn
import torch.nn.functional as F
from .kernels import (
    triton_sparse_moe,
    triton_gated_shortconv,
    triton_fp4_fakequant,
)


@dataclass
class TAISLMConfig:
    """TAI-SLM v1.1 mimari yapılandırması (16B BLT + 2-Tur Looped MoE + 3->2 Fold + Byte-MTP)."""
    vocab_size: int = 256
    seq_len: int = 512
    patch_size: int = 16
    d_local: int = 192
    d_global: int = 256
    n_heads: int = 4
    d_expert: int = 512
    num_experts: int = 8
    top_k: int = 2
    num_loops: int = 2
    mtp_depth: int = 3  # t+1 (main), t+2, t+3

    def to_dict(self) -> dict:
        return asdict(self)


# =========================================================
# 1. Yardımcı Bileşenler: RMSNorm, Partial RoPE, FP4-Aware Linear
# =========================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        norm = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(orig_dtype)


class QADLinear(nn.Linear):
    """Pretraining'de normal BF16 Linear; FP4 QAD açılınca Triton E2M1 (Block=16) + STE uygular."""
    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__(in_features, out_features, bias=bias)
        self.fp4_qad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = triton_fp4_fakequant(self.weight) if self.fp4_qad else self.weight
        return F.linear(x, w, self.bias)


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, partial_ratio: float = 1.0) -> torch.Tensor:
    """
    x: (B, H, S, head_dim)
    partial_ratio=0.5 -> LFM3 tarzı Partial RoPE (sadece ilk yarı döner, ikinci yarı pozisyondan bağımsız kalır!)
    """
    head_dim = x.size(-1)
    rot_dim = int(head_dim * partial_ratio)
    rot_dim = (rot_dim // 2) * 2
    if rot_dim == 0:
        return x

    x_rot = x[..., :rot_dim]
    x_pass = x[..., rot_dim:]

    half = rot_dim // 2
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    c = cos[:, :, :x.size(2), :half]
    s = sin[:, :, :x.size(2), :half]
    out_rot = torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
    return torch.cat([out_rot, x_pass], dim=-1) if rot_dim < head_dim else out_rot


def build_rope_cache(max_seq: int, head_dim: int, base: float = 10000.0, device=None):
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    t = torch.arange(max_seq, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (S, half)
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


# =========================================================
# 2. Foldable 3 -> 2 FFN (Sorumluluk Genişliği K=3 -> 2 Kesin Katlama)
# =========================================================
class FoldableFFN(nn.Module):
    """
    Eğitimde 3 katmanlı: W1 -> SiLU -> W2 -> (alpha*SiLU + (1-alpha)*I) -> W3
    Eğitim sonunda (alpha=0): W_down = W3 @ W2 ile SIFIR KAYIPLA 2 katmana katlanır!
    """
    def __init__(self, d_model: int, d_hidden: int):
        super().__init__()
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.anneal = 1.0
        self.folded = False
        self.register_buffer("anneal_t", torch.tensor(1.0, dtype=torch.float32), persistent=False)

        self.w1 = QADLinear(d_model, d_hidden, bias=False)
        self.w2 = QADLinear(d_hidden, d_hidden, bias=False)
        self.w3 = QADLinear(d_hidden, d_model, bias=False)
        self.w_down_folded = None

    def _apply(self, fn):
        super()._apply(fn)
        self.anneal_t = self.anneal_t.float()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = F.silu(self.w1(x))
        if self.folded:
            return self.w_down_folded(h1)
        z2 = self.w2(h1)
        a = self.anneal_t.to(z2.dtype)
        h2 = a * F.silu(z2) + (1.0 - a) * z2
        return self.w3(h2)

    @torch.no_grad()
    def fold(self):
        if self.folded:
            return
        # Kesin matris katlama: W3 @ W2 (FP32 çarpıp native dtype'a dön)
        w_merged = (self.w3.weight.float() @ self.w2.weight.float()).to(self.w1.weight.dtype)
        self.w_down_folded = QADLinear(self.d_hidden, self.d_model, bias=False).to(
            device=self.w1.weight.device, dtype=self.w1.weight.dtype
        )
        self.w_down_folded.weight.copy_(w_merged)
        self.w_down_folded.fp4_qad = self.w1.fp4_qad
        self.w2 = None
        self.w3 = None
        self.folded = True


# =========================================================
# 3. Head-Wise Gated Attention (Global Partial-RoPE veya Dar SWA)
# =========================================================
class HeadWiseGatedAttention(nn.Module):
    """
    LFM3 tarzı Head-Wise Gated Attention:
    - Her attention başlığının çıktısı sigmoid kapı ile ölçeklenir (outlier bastırır, FP4 dostu!).
    - window_size=None -> Global Attention + Partial RoPE (partial_ratio=0.5).
    - window_size=W    -> Dar Sliding-Window Attention (SWA) + Full RoPE (partial_ratio=1.0).
    """
    def __init__(self, d_model: int, n_heads: int, max_seq: int, window_size: int = None):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size
        self.partial_ratio = 1.0 if window_size is not None else 0.5

        self.qkv = QADLinear(d_model, d_model * 3, bias=False)
        # Head-wise sigmoid gate: her başlık için skaler kapı
        self.head_gate = QADLinear(d_model, n_heads, bias=False)
        self.proj = QADLinear(d_model, d_model, bias=False)

        cos, sin = build_rope_cache(max_seq, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        if window_size is not None:
            # Causal Sliding-Window mask (S, S)
            idx = torch.arange(max_seq)
            diff = idx[:, None] - idx[None, :]
            swa_mask = (diff >= 0) & (diff < window_size)
            self.register_buffer("swa_mask", swa_mask, persistent=False)
        else:
            self.swa_mask = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        qkv = self.qkv(x).view(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        cos = self.rope_cos.to(dtype=x.dtype)
        sin = self.rope_sin.to(dtype=x.dtype)
        q = apply_rotary_emb(q, cos, sin, partial_ratio=self.partial_ratio)
        k = apply_rotary_emb(k, cos, sin, partial_ratio=self.partial_ratio)

        if self.swa_mask is not None:
            mask = self.swa_mask[:S, :S]
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # Head-wise sigmoid gating: (B, S, H) -> (B, H, S, 1)
        gate = torch.sigmoid(self.head_gate(x).float()).to(x.dtype).transpose(1, 2).unsqueeze(-1)
        out = (out * gate).transpose(1, 2).contiguous().view(B, S, D)
        return self.proj(out)


# =========================================================
# 4. Triton Fused Gated ShortConv Katmanı (k=7, Causal, Cache'siz!)
# =========================================================
class GatedShortConvLayer(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 7):
        super().__init__()
        self.in_proj = QADLinear(d_model, d_model * 2, bias=False)
        self.conv_w = nn.Parameter(torch.randn(d_model, kernel_size) * (1.0 / math.sqrt(kernel_size)))
        self.out_proj = QADLinear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v, gate = self.in_proj(x).chunk(2, dim=-1)
        y = triton_gated_shortconv(v, gate, self.conv_w)
        return self.out_proj(y)


# =========================================================
# 5. Hiyerarşik Triton Sparse MoE
#    - DeepSeek-V4.1: Auxiliary-Loss-Free Dynamic Bias + Adaptive Temp
#    - Inkling-2-Mini + Nerf: Cross-Loop Expert Cooldown (-λ * p_prev)
#    - Shared Manager (3->2 Foldable) + 8 Routed Experts (detach_input=True)
#    - Opsiyonel Çift CUDA Stream (Shared Tensor Core || Router CUDA Core)
# =========================================================
class HierarchicalLoopedMoE(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_expert: int,
        num_experts: int = 8,
        top_k: int = 2,
        cooldown_lambda: float = 0.4,
        bias_lr: float = 5e-3,
        use_dual_stream: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.cooldown_lambda = cooldown_lambda
        self.bias_lr = bias_lr
        self.use_dual_stream = use_dual_stream
        self.fp4_qad = False

        # Shared Manager: 3 -> 2 Matris Katlamalı temiz global gradyan omurgası
        self.shared_manager = FoldableFFN(d_model, d_expert)

        # Cosine-Normalized Router + Learnable Scale (sınırlı logit -> dengeli bias & cooldown!)
        self.router = QADLinear(d_model * 2, num_experts, bias=False)
        self.log_scale = nn.Parameter(torch.tensor(math.log(4.0)))

        # DeepSeek-V4.1 Auxiliary-Loss-Free Dynamic Bias (gradyan ALMAZ!)
        self.register_buffer("expert_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.register_buffer("_accum_load", torch.zeros(num_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("last_expert_load", torch.full((num_experts,), top_k / num_experts, dtype=torch.float32), persistent=False)
        self._accum_steps = 0

        # 8 Routed Experts (Triton Sparse MoE için yığılmış ağırlıklar)
        self.W1 = nn.Parameter(torch.empty(num_experts, d_model, d_expert))
        self.W2 = nn.Parameter(torch.empty(num_experts, d_expert, d_model))
        nn.init.normal_(self.W1, std=1.0 / math.sqrt(d_model))
        nn.init.normal_(self.W2, std=1.0 / math.sqrt(d_expert))

        self.expert_gate = nn.Parameter(torch.tensor(0.5))
        self._aux_stream = None

    def _get_aux_stream(self, device):
        if self._aux_stream is None and device.type == "cuda":
            self._aux_stream = torch.cuda.Stream(device=device)
        return self._aux_stream

    def _apply(self, fn):
        """model.to(dtype=bfloat16) çağrısında 8 elemanlık bias/load buffer'larını FP32'de kilitle!"""
        super()._apply(fn)
        self.expert_bias = self.expert_bias.float()
        self._accum_load = self._accum_load.float()
        self.last_expert_load = self.last_expert_load.float()
        return self

    @torch.no_grad()
    def update_load_balance_bias(self):
        """DeepSeek-V4.1 Aux-Loss-Free: İki turun toplam yüküne göre bias güncelle (sıfır loss cezası!)."""
        if self._accum_steps == 0:
            return
        avg_load = self._accum_load / self._accum_steps
        self.last_expert_load.copy_(avg_load)
        target = self.top_k / self.num_experts
        # Aşırı yüklenen uzmana -gamma, az yüklenene +gamma (FP32 -> swamping yok!)
        delta = torch.sign(target - avg_load) * self.bias_lr
        self.expert_bias.add_(delta)
        self.expert_bias.clamp_(-4.0, 4.0)
        self._accum_load.zero_()
        self._accum_steps = 0

    def _compute_routing(self, x: torch.Tensor, step_emb: torch.Tensor, prev_probs: torch.Tensor = None):
        B, S, D = x.shape
        step_exp = step_emb.expand(B, S, D)
        router_in = F.normalize(torch.cat([x, step_exp], dim=-1).float(), dim=-1)
        w_r = triton_fp4_fakequant(self.router.weight) if self.router.fp4_qad else self.router.weight
        w_norm = F.normalize(w_r.float(), dim=-1)
        scale = torch.exp(self.log_scale.float()).clamp(1.0, 8.0)
        raw_logits = F.linear(router_in, w_norm) * scale

        # DeepSeek-V4.1 Dynamic Bias + Cross-Loop Expert Cooldown (önceki tur nerf'i!)
        sel_logits = raw_logits + self.expert_bias.view(1, 1, -1)
        if prev_probs is not None:
            sel_logits = sel_logits - self.cooldown_lambda * prev_probs
        probs = F.softmax(raw_logits, dim=-1)
        sel_probs = F.softmax(sel_logits, dim=-1)
        _, topk_ids = torch.topk(sel_logits, self.top_k, dim=-1)
        topk_w = torch.gather(probs, -1, topk_ids)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-8)).to(x.dtype)
        return topk_ids, topk_w, sel_probs.detach()

    def forward(self, x: torch.Tensor, step_emb: torch.Tensor, prev_probs: torch.Tensor = None):
        B, S, D = x.shape

        # Çift CUDA Stream: Shared Manager (Tensor Core) || Router Hazırlığı (CUDA Core)
        stream = self._get_aux_stream(x.device) if (self.use_dual_stream and x.is_cuda) else None
        if stream is not None:
            stream.wait_stream(torch.cuda.current_stream(x.device))
            with torch.cuda.stream(stream):
                topk_ids, topk_w, cur_probs = self._compute_routing(x, step_emb, prev_probs)
            shared_out = self.shared_manager(x)
            torch.cuda.current_stream(x.device).wait_stream(stream)
        else:
            shared_out = self.shared_manager(x)
            topk_ids, topk_w, cur_probs = self._compute_routing(x, step_emb, prev_probs)

        # Yük istatistiğini biriktir (gradyansız, sıfır sync!)
        if self.training:
            with torch.no_grad():
                flat_ids = topk_ids.reshape(-1)
                ones = torch.ones(flat_ids.numel(), device=x.device, dtype=torch.float32)
                counts = torch.zeros(self.num_experts, device=x.device, dtype=torch.float32)
                counts.scatter_add_(0, flat_ids, ones)
                self._accum_load.add_(counts / (B * S))
                self._accum_steps += 1

        # FP4 QAD aktifse uzman ağırlıklarına da Triton E2M1 uygula
        W1 = triton_fp4_fakequant(self.W1) if self.fp4_qad else self.W1
        W2 = triton_fp4_fakequant(self.W2) if self.fp4_qad else self.W2

        # Triton Sparse MoE (detach_input=True -> dX tamamen atlanır!)
        routed_flat = triton_sparse_moe(
            x.reshape(B * S, D).contiguous(),
            W1, W2,
            topk_ids.reshape(B * S, self.top_k),
            topk_w.reshape(B * S, self.top_k),
            detach_input=True,
        )
        routed_out = routed_flat.view(B, S, D)

        return shared_out + self.expert_gate * routed_out, cur_probs


# =========================================================
# 6. Prelude / Postlude Bloğu (Global Attention + Sandwich Norm + Foldable FFN)
# =========================================================
class GlobalSandwichBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_seq: int):
        super().__init__()
        self.pre_norm1 = RMSNorm(d_model)
        self.attn = HeadWiseGatedAttention(d_model, n_heads, max_seq=max_seq, window_size=None)
        self.post_norm1 = RMSNorm(d_model)

        self.pre_norm2 = RMSNorm(d_model)
        self.ffn = FoldableFFN(d_model, d_ff)
        self.post_norm2 = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.post_norm1(self.attn(self.pre_norm1(x)))
        x = x + self.post_norm2(self.ffn(self.pre_norm2(x)))
        return x


# =========================================================
# 7. Looped Core Bloğu (3 Katmanlı Token-Mixer: ShortConv -> ShortConv -> Dar SWA)
#    + Hiyerarşik Triton Sparse MoE + Cross-Pass Message Gate
# =========================================================
class LoopedCoreBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_expert: int, num_experts: int,
                 top_k: int, max_patches: int, swa_window: int = 32):
        super().__init__()
        # 1) Gated ShortConv #1 (cache'siz)
        self.n_c1_in = RMSNorm(d_model)
        self.conv1 = GatedShortConvLayer(d_model, kernel_size=7)
        self.n_c1_out = RMSNorm(d_model)

        # 2) Gated ShortConv #2 (cache'siz)
        self.n_c2_in = RMSNorm(d_model)
        self.conv2 = GatedShortConvLayer(d_model, kernel_size=7)
        self.n_c2_out = RMSNorm(d_model)

        # 3) Dar SWA (Global KV-Cache YOK!)
        self.n_swa_in = RMSNorm(d_model)
        self.swa = HeadWiseGatedAttention(d_model, n_heads, max_seq=max_patches, window_size=swa_window)
        self.n_swa_out = RMSNorm(d_model)

        # Hiyerarşik Triton Sparse MoE
        self.n_moe_in = RMSNorm(d_model)
        self.moe = HierarchicalLoopedMoE(
            d_model, d_expert, num_experts=num_experts, top_k=top_k,
            cooldown_lambda=0.4, bias_lr=5e-3, use_dual_stream=True,
        )
        self.n_moe_out = RMSNorm(d_model)

        # Inkling-2-Mini tarzı Cross-Pass Message Gate (2. turda 1. turdan kapılı mesaj)
        self.cross_pass_gate = QADLinear(d_model * 2, d_model, bias=False)

    def forward(self, x: torch.Tensor, step_emb: torch.Tensor,
                prev_state: torch.Tensor = None, prev_probs: torch.Tensor = None):
        if prev_state is not None:
            g_msg = torch.sigmoid(self.cross_pass_gate(torch.cat([x, prev_state], dim=-1)).float()).to(x.dtype)
            x = x + 0.25 * g_msg * prev_state

        x = x + self.n_c1_out(self.conv1(self.n_c1_in(x + step_emb)))
        x = x + self.n_c2_out(self.conv2(self.n_c2_in(x)))
        x = x + self.n_swa_out(self.swa(self.n_swa_in(x)))

        moe_out, cur_probs = self.moe(self.n_moe_in(x), step_emb, prev_probs=prev_probs)
        x = x + self.n_moe_out(moe_out)
        return x, cur_probs


# =========================================================
# 8. Local Byte Bloğu (BLT Encoder & Decoder için)
# =========================================================
class LocalByteBlock(nn.Module):
    def __init__(self, d_local: int, n_heads: int, max_seq: int, swa_window: int = 64):
        super().__init__()
        self.n1 = RMSNorm(d_local)
        self.attn = HeadWiseGatedAttention(d_local, n_heads, max_seq=max_seq, window_size=swa_window)
        self.n2 = RMSNorm(d_local)
        self.ffn = FoldableFFN(d_local, d_local * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x))
        x = x + self.ffn(self.n2(x))
        return x


# =========================================================
# 9. TAM MODEL: TAI-SLM v1.1 (SPEC.md Birebir Uygulaması)
# =========================================================
class TAISLM(nn.Module):
    def __init__(
        self,
        config: TAISLMConfig = None,
        *,
        vocab_size: int = None,
        seq_len: int = None,
        patch_size: int = None,
        d_local: int = None,
        d_global: int = None,
        n_heads: int = None,
        d_expert: int = None,
        num_experts: int = None,
        top_k: int = None,
        num_loops: int = None,
        mtp_depth: int = None,
    ):
        super().__init__()
        if isinstance(config, TAISLMConfig):
            cfg_dict = config.to_dict()
        elif isinstance(config, dict):
            cfg_dict = TAISLMConfig(**config).to_dict()
        else:
            cfg_dict = TAISLMConfig().to_dict()

        overrides = dict(
            vocab_size=vocab_size, seq_len=seq_len, patch_size=patch_size,
            d_local=d_local, d_global=d_global, n_heads=n_heads,
            d_expert=d_expert, num_experts=num_experts, top_k=top_k,
            num_loops=num_loops, mtp_depth=mtp_depth,
        )
        for k, v in overrides.items():
            if v is not None:
                cfg_dict[k] = v

        cfg = TAISLMConfig(**cfg_dict)
        self.config = cfg
        assert cfg.seq_len % cfg.patch_size == 0

        self.vocab_size = cfg.vocab_size
        self.seq_len = cfg.seq_len
        self.patch_size = cfg.patch_size
        self.num_patches = cfg.seq_len // cfg.patch_size
        self.d_local = cfg.d_local
        self.d_global = cfg.d_global
        self.num_loops = cfg.num_loops
        self.mtp_depth = cfg.mtp_depth

        # 1) Local Byte Encoder (16-byte patching)
        self.byte_emb = nn.Embedding(cfg.vocab_size, cfg.d_local)
        self.enc_blocks = nn.ModuleList([
            LocalByteBlock(cfg.d_local, cfg.n_heads, max_seq=cfg.seq_len, swa_window=64) for _ in range(2)
        ])
        self.patch_in_pos = nn.Embedding(cfg.patch_size, cfg.d_local)
        self.patch_pool_attn = QADLinear(cfg.d_local, 1, bias=False)
        self.enc_to_global = QADLinear(cfg.d_local * 2, cfg.d_global, bias=False)

        # 2) Prelude (Loop dışı — 1. Global KV-Cache)
        self.prelude = GlobalSandwichBlock(cfg.d_global, cfg.n_heads, d_ff=cfg.d_expert, max_seq=self.num_patches)

        # 3) Looped Core (T=2 sabit tur, 0 Global KV-Cache!)
        self.step_emb = nn.Embedding(cfg.num_loops, cfg.d_global)
        self.core = LoopedCoreBlock(
            d_model=cfg.d_global, n_heads=cfg.n_heads, d_expert=cfg.d_expert,
            num_experts=cfg.num_experts, top_k=cfg.top_k,
            max_patches=self.num_patches, swa_window=min(32, self.num_patches),
        )

        # 4) Postlude (Loop dışı — 2. Global KV-Cache)
        self.postlude = GlobalSandwichBlock(cfg.d_global, cfg.n_heads, d_ff=cfg.d_expert, max_seq=self.num_patches)
        self.global_out_norm = RMSNorm(cfg.d_global)
        self.bos_patch = nn.Parameter(torch.zeros(1, 1, cfg.d_global))

        # 5) Local Byte Decoder + Byte-MTP
        self.global_to_local = QADLinear(cfg.d_global, cfg.d_local, bias=False)
        self.dec_in_patch_pos = nn.Embedding(cfg.patch_size, cfg.d_local)
        self.dec_blocks = nn.ModuleList([
            LocalByteBlock(cfg.d_local, cfg.n_heads, max_seq=cfg.seq_len, swa_window=64) for _ in range(2)
        ])
        self.out_norm = RMSNorm(cfg.d_local)
        self.lm_head = nn.Linear(cfg.d_local, cfg.vocab_size, bias=False)

        # Byte-MTP yardımcı projeksiyonları (t+2, t+3) — hafif, inference'ta atılabilir!
        self.mtp_projs = nn.ModuleList([
            nn.Sequential(QADLinear(cfg.d_local, cfg.d_local, bias=False), nn.SiLU())
            for _ in range(max(0, cfg.mtp_depth - 1))
        ])

    def set_fold_anneal(self, alpha: float):
        for m in self.modules():
            if isinstance(m, FoldableFFN):
                m.anneal = alpha
                m.anneal_t.fill_(alpha)

    def set_dual_stream(self, enabled: bool):
        self.core.moe.use_dual_stream = enabled

    def fold_all(self):
        for m in self.modules():
            if isinstance(m, FoldableFFN):
                m.fold()

    def enable_fp4_qad(self, enabled: bool = True):
        for m in self.modules():
            if isinstance(m, (QADLinear, HierarchicalLoopedMoE)):
                m.fp4_qad = enabled

    def update_moe_biases(self):
        self.core.moe.update_load_balance_bias()

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None,
                use_mtp: bool = True, return_loop_probs: bool = False):
        B, S = idx.shape
        P = S // self.patch_size

        # 1) Local Byte Encoder -> {patch_size}-byte patch latents
        h = self.byte_emb(idx)
        for blk in self.enc_blocks:
            h = blk(h)

        h_p = h.view(B, P, self.patch_size, self.d_local)
        h_p_pos = h_p + self.patch_in_pos.weight.view(1, 1, self.patch_size, self.d_local)
        w = F.softmax(self.patch_pool_attn(h_p_pos).float(), dim=2).to(h.dtype)
        pooled = (h_p_pos * w).sum(dim=2)
        last_b = h_p[:, :, -1, :]
        g = self.enc_to_global(torch.cat([pooled, last_b], dim=-1))

        # 2) Prelude (1. Global Attention)
        g = self.prelude(g)

        # 3) Looped Core (T = 2 sabit tur, Cross-Pass Gate + Expert Cooldown!)
        prev_state = None
        prev_probs = None
        loop_probs = []
        for t in range(self.num_loops):
            s_emb = self.step_emb.weight[t].view(1, 1, self.d_global)
            g_in = g
            g, cur_probs = self.core(g, s_emb, prev_state=prev_state, prev_probs=prev_probs)
            prev_state = g_in
            prev_probs = cur_probs
            if return_loop_probs:
                loop_probs.append(cur_probs.mean(dim=(0, 1)).cpu())

        # 4) Postlude (2. Global Attention)
        g = self.global_out_norm(self.postlude(g))

        # 5) Causal Shift (G[p-1] -> Patch p) & Local Byte Decoder
        bos = self.bos_patch.expand(B, 1, self.d_global)
        shifted_g = torch.cat([bos, g[:, :-1, :]], dim=1)
        g_loc = self.global_to_local(shifted_g)
        g_exp = (g_loc.unsqueeze(2) + self.dec_in_patch_pos.weight.view(1, 1, self.patch_size, self.d_local)).reshape(B, S, self.d_local)

        dec_h = h + g_exp
        for blk in self.dec_blocks:
            dec_h = blk(dec_h)
        dec_norm = self.out_norm(dec_h)
        logits = self.lm_head(dec_norm)

        loss = None
        main_loss = None
        if targets is not None:
            # targets shape: (B, S) -> main loss = byte(t+1)
            main_loss = F.cross_entropy(logits.float().reshape(-1, self.vocab_size), targets.reshape(-1))
            loss = main_loss

            # Byte-MTP: byte(t+2), byte(t+3) (eğitimde yoğun sinyal, sıfır MoE aux loss!)
            if use_mtp and len(self.mtp_projs) > 0:
                mtp_h = dec_norm
                for k_idx, proj in enumerate(self.mtp_projs):
                    shift = k_idx + 1  # shift=1 -> t+2, shift=2 -> t+3
                    mtp_h = mtp_h + proj(mtp_h)
                    mtp_logits = self.lm_head(mtp_h[:, :-shift, :]).float()
                    mtp_targets = targets[:, shift:]
                    mtp_l = F.cross_entropy(mtp_logits.reshape(-1, self.vocab_size), mtp_targets.reshape(-1))
                    loss = loss + (0.25 / len(self.mtp_projs)) * mtp_l

        return logits, loss, main_loss, loop_probs

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_bytes: int = 300, temperature: float = 0.8, top_k: int = 25):
        self.eval()
        for _ in range(max_new_bytes):
            cur = idx[:, -self.seq_len:]
            cur_len = cur.size(1)
            rem = cur_len % self.patch_size
            if rem != 0:
                pad = torch.zeros((cur.size(0), self.patch_size - rem), dtype=torch.long, device=cur.device)
                cur_pad = torch.cat([cur, pad], dim=1)
                logits, _, _, _ = self(cur_pad, targets=None, use_mtp=False)
                next_logits = logits[:, cur_len - 1, :].float() / temperature
            else:
                logits, _, _, _ = self(cur, targets=None, use_mtp=False)
                next_logits = logits[:, -1, :].float() / temperature

            if top_k is not None:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(next_logits, dim=-1)
            next_b = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_b], dim=1)
        return idx
