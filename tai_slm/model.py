import math
from dataclasses import dataclass, asdict
import torch
import torch.nn as nn
import torch.nn.functional as F
from .kernels import (
    triton_sparse_moe,
    triton_gated_shortconv,
    triton_fp4_fakequant,
    triton_plain_2l_ffn,
    triton_qkv_qk_norm_rope,
    triton_head_gate_transpose,
    triton_shortconv_step_inplace,
    triton_moe_step_single,
    detect_torch_fp8_mode,
    fp8_rowwise_linear,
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
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        return F.rms_norm(x, (x.size(-1),), w, self.eps)


class QADLinear(nn.Linear):
    """Pretraining'de normal BF16 Linear; FP4 QAD veya Rowwise FP8 destekler."""
    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__(in_features, out_features, bias=bias)
        self.fp4_qad = False
        self._cached_fp4_w = None
        self.fp8_train = False
        self._fp8_mode = "off"

    def train(self, mode: bool = True):
        self._cached_fp4_w = None
        return super().train(mode)

    def _get_weight(self) -> torch.Tensor:
        if not self.fp4_qad:
            return self.weight
        if (not self.training) and (not torch.is_grad_enabled()):
            c = self._cached_fp4_w
            if c is None or c.device != self.weight.device or c.dtype != self.weight.dtype:
                with torch.no_grad():
                    c = triton_fp4_fakequant(self.weight)
                self._cached_fp4_w = c
            return c
        return triton_fp4_fakequant(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.fp4_qad) and self.fp8_train and self.training and torch.is_grad_enabled():
            return fp8_rowwise_linear(x, self.weight, self.bias, mode=self._fp8_mode)
        return F.linear(x, self._get_weight(), self.bias)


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
    def __init__(self, d_model: int, d_hidden: int, foldable: bool = True):
        super().__init__()
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.anneal = 1.0 if foldable else 0.0
        self.folded = not foldable
        self.register_buffer("anneal_t", torch.tensor(self.anneal, dtype=torch.float32), persistent=False)

        self.w1 = QADLinear(d_model, d_hidden, bias=False)
        if foldable:
            self.w2 = QADLinear(d_hidden, d_hidden, bias=False)
            self.w3 = QADLinear(d_hidden, d_model, bias=False)
            self.w_down_folded = None
        else:
            self.w2 = None
            self.w3 = None
            self.w_down_folded = QADLinear(d_hidden, d_model, bias=False)

    def _apply(self, fn):
        super()._apply(fn)
        self.anneal_t = self.anneal_t.float()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.folded:
            if (not self.w1.fp4_qad) and self.w1.fp8_train and self.training and torch.is_grad_enabled():
                return self.w_down_folded(F.silu(self.w1(x)))
            return triton_plain_2l_ffn(x, self.w1._get_weight(), self.w_down_folded._get_weight())
        h1 = F.silu(self.w1(x))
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
        self.w_down_folded.fp8_train = self.w1.fp8_train
        self.w_down_folded._fp8_mode = self.w1._fp8_mode
        self.w2 = None
        self.w3 = None
        self.folded = True


# =========================================================
# 3. Head-Wise Gated Attention (Global Partial-RoPE veya Dar SWA)
# =========================================================
_FLEX_ATTN_COMPILED = None
_FLEX_MASK_CACHE = {}


def _get_flex_swa(seq_len: int, window_size: int, device: torch.device):
    global _FLEX_ATTN_COMPILED
    if _FLEX_ATTN_COMPILED is None:
        from torch.nn.attention.flex_attention import flex_attention
        _FLEX_ATTN_COMPILED = torch.compile(flex_attention, dynamic=True)
    key = (int(seq_len), int(window_size), device.type, device.index)
    bm = _FLEX_MASK_CACHE.get(key)
    if bm is None:
        from torch.nn.attention.flex_attention import create_block_mask
        w = int(window_size)
        bm = create_block_mask(
            lambda b, h, q_idx, kv_idx: (q_idx >= kv_idx) & (q_idx - kv_idx < w),
            B=None, H=None, Q_LEN=int(seq_len), KV_LEN=int(seq_len), device=device,
        )
        _FLEX_MASK_CACHE[key] = bm
    return _FLEX_ATTN_COMPILED, bm


class HeadWiseGatedAttention(nn.Module):
    """
    LFM3 tarzı Head-Wise Gated Attention:
    - Her attention başlığının çıktısı sigmoid kapı ile ölçeklenir (outlier bastırır, FP4 dostu!).
    - window_size=None -> Global Attention + Partial RoPE (partial_ratio=0.5).
    - window_size=W    -> Dar Sliding-Window Attention (SWA) + Full RoPE (partial_ratio=1.0).
    - n_kv_heads != n_heads iken sıfır-kopya Grouped-Query Attention (GQA) kullanır.
    - use_qk_norm=True iken Q ve K üzerinde head_dim RMSNorm uygular.
    """
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_seq: int,
        window_size: int = None,
        n_kv_heads: int = None,
        use_qk_norm: bool = False,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else int(n_kv_heads)
        assert self.n_kv_heads >= 1 and self.n_heads % self.n_kv_heads == 0, (
            f"n_heads ({self.n_heads}) n_kv_heads ({self.n_kv_heads}) ile tam bölünmeli"
        )
        self.use_gqa = (self.n_kv_heads != self.n_heads)
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.window_size = window_size
        self.partial_ratio = 1.0 if window_size is not None else 0.5
        self.rope_theta = float(rope_theta)
        self.use_qk_norm = bool(use_qk_norm)

        self.qkv = QADLinear(d_model, self.q_dim + 2 * self.kv_dim, bias=False)
        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        else:
            self.q_norm = None
            self.k_norm = None
        # Head-wise sigmoid gate: her başlık için skaler kapı
        self.head_gate = QADLinear(d_model, n_heads, bias=False)
        self.proj = QADLinear(d_model, d_model, bias=False)

        cos, sin = build_rope_cache(max_seq, self.head_dim, base=self.rope_theta)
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

    def _project_qkv(self, x: torch.Tensor):
        B, S, _ = x.shape
        q, k, v = self.qkv(x).split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        return q, k, v

    def _get_rope_raw(self, length: int, device):
        if length <= self.rope_cos.size(2):
            return self.rope_cos, self.rope_sin
        c_all, s_all = build_rope_cache(length, self.head_dim, base=self.rope_theta, device=device)
        return c_all.to(dtype=self.rope_cos.dtype), s_all.to(dtype=self.rope_sin.dtype)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
        B, S, _ = x.shape
        q_w = self.q_norm.weight if self.q_norm is not None else None
        k_w = self.k_norm.weight if self.k_norm is not None else None
        cos, sin = self._get_rope_raw(S, x.device)
        q, k, v = triton_qkv_qk_norm_rope(
            self.qkv(x), q_w, k_w, cos, sin,
            self.n_heads, self.n_kv_heads, partial_ratio=self.partial_ratio, eps=1e-6,
        )

        if attn_mask is not None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, enable_gqa=self.use_gqa)
        elif self.swa_mask is not None:
            if S <= self.window_size:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.use_gqa)
            elif x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and self.head_dim >= 16 and S >= 128 and (S % 64 == 0):
                flex_fn, bm = _get_flex_swa(S, self.window_size, x.device)
                out = flex_fn(q, k, v, block_mask=bm, enable_gqa=self.use_gqa)
            else:
                mask = self.swa_mask[:S, :S]
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=self.use_gqa)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.use_gqa)

        out = triton_head_gate_transpose(out, self.head_gate(x))
        return self.proj(out)

    def _get_rope(self, start: int, length: int, device, dtype):
        end = start + length
        if end <= self.rope_cos.size(2):
            cos = self.rope_cos[:, :, start:end, :]
            sin = self.rope_sin[:, :, start:end, :]
        else:
            cos_all, sin_all = build_rope_cache(end, self.head_dim, base=self.rope_theta, device=device)
            cos = cos_all[:, :, start:end, :]
            sin = sin_all[:, :, start:end, :]
        return cos.to(device=device, dtype=dtype), sin.to(device=device, dtype=dtype)

    @torch.no_grad()
    def prefill_with_cache(self, x: torch.Tensor, max_cache_len: int = None, shared_rope: tuple = None):
        B, S, _ = x.shape
        cap_rope = max(S + 16, max_cache_len or self.rope_cos.size(2))
        if shared_rope is not None and shared_rope[0].size(2) >= cap_rope:
            r_cos, r_sin = shared_rope
        elif cap_rope <= self.rope_cos.size(2):
            r_cos = self.rope_cos[:, :, :cap_rope, :]
            r_sin = self.rope_sin[:, :, :cap_rope, :]
        else:
            c_all, s_all = build_rope_cache(cap_rope, self.head_dim, base=self.rope_theta, device=x.device)
            r_cos = c_all.to(dtype=self.rope_cos.dtype)
            r_sin = s_all.to(dtype=self.rope_sin.dtype)

        q_w = self.q_norm.weight if self.q_norm is not None else None
        k_w = self.k_norm.weight if self.k_norm is not None else None
        q, k, v = triton_qkv_qk_norm_rope(
            self.qkv(x), q_w, k_w, r_cos, r_sin,
            self.n_heads, self.n_kv_heads, partial_ratio=self.partial_ratio, eps=1e-6,
        )

        if self.window_size is not None:
            W = self.window_size
            if self.swa_mask is not None and S <= self.swa_mask.size(0):
                mask = self.swa_mask[:S, :S]
            else:
                idx = torch.arange(S, device=x.device)
                diff = idx[:, None] - idx[None, :]
                mask = (diff >= 0) & (diff < W)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=self.use_gqa)

            k_win = torch.zeros((B, self.n_kv_heads, W, self.head_dim), device=x.device, dtype=x.dtype)
            v_win = torch.zeros_like(k_win)
            start = max(0, S - W)
            slots = torch.arange(start, S, device=x.device) % W
            k_win[:, :, slots, :] = k[:, :, start:S, :]
            v_win[:, :, slots, :] = v[:, :, start:S, :]
            cache = {
                "type": "swa",
                "k": k_win,
                "v": v_win,
                "pos": S,
                "W": W,
                "pos_t": torch.tensor([S], device=x.device, dtype=torch.long),
                "arange": torch.arange(W, device=x.device, dtype=torch.long),
                "rope_cos": r_cos,
                "rope_sin": r_sin,
            }
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.use_gqa)
            cap = max(S, max_cache_len or self.rope_cos.size(2))
            k_buf = torch.zeros((B, self.n_kv_heads, cap, self.head_dim), device=x.device, dtype=x.dtype)
            v_buf = torch.zeros_like(k_buf)
            k_buf[:, :, :S, :] = k
            v_buf[:, :, :S, :] = v
            cache = {
                "type": "global",
                "k": k_buf,
                "v": v_buf,
                "pos": S,
                "pos_t": torch.tensor([S], device=x.device, dtype=torch.long),
                "arange": torch.arange(cap, device=x.device, dtype=torch.long),
                "rope_cos": r_cos,
                "rope_sin": r_sin,
            }

        out = triton_head_gate_transpose(out, self.head_gate(x))
        return self.proj(out), cache

    @torch.no_grad()
    def step_with_cache(self, x: torch.Tensor, cache: dict) -> torch.Tensor:
        B, S, _ = x.shape
        pos = cache["pos"]
        q_w = self.q_norm.weight if self.q_norm is not None else None
        k_w = self.k_norm.weight if self.k_norm is not None else None
        if pos + S <= cache["rope_cos"].size(2):
            cos = cache["rope_cos"][:, :, pos : pos + S, :]
            sin = cache["rope_sin"][:, :, pos : pos + S, :]
        else:
            cos_all, sin_all = build_rope_cache(pos + S, self.head_dim, base=self.rope_theta, device=x.device)
            cos = cos_all[:, :, pos : pos + S, :].to(dtype=self.rope_cos.dtype)
            sin = sin_all[:, :, pos : pos + S, :].to(dtype=self.rope_sin.dtype)
        q, k, v = triton_qkv_qk_norm_rope(
            self.qkv(x), q_w, k_w, cos, sin,
            self.n_heads, self.n_kv_heads, partial_ratio=self.partial_ratio, eps=1e-6,
        )

        if cache["type"] == "swa":
            W = cache["W"]
            slot = pos % W
            cache["k"][:, :, slot : slot + 1, :] = k
            cache["v"][:, :, slot : slot + 1, :] = v
            new_pos = pos + 1
            cache["pos"] = new_pos
            valid_len = min(new_pos, W)
            out = F.scaled_dot_product_attention(
                q, cache["k"][:, :, :valid_len, :], cache["v"][:, :, :valid_len, :],
                is_causal=False, enable_gqa=self.use_gqa,
            )
        else:
            if pos >= cache["k"].size(2):
                new_cap = max(pos + 1, cache["k"].size(2) * 2)
                new_k = torch.zeros((B, self.n_kv_heads, new_cap, self.head_dim), device=x.device, dtype=x.dtype)
                new_v = torch.zeros_like(new_k)
                new_k[:, :, :pos, :] = cache["k"][:, :, :pos, :]
                new_v[:, :, :pos, :] = cache["v"][:, :, :pos, :]
                cache["k"] = new_k
                cache["v"] = new_v
            cache["k"][:, :, pos : pos + 1, :] = k
            cache["v"][:, :, pos : pos + 1, :] = v
            new_pos = pos + 1
            cache["pos"] = new_pos
            out = F.scaled_dot_product_attention(
                q, cache["k"][:, :, :new_pos, :], cache["v"][:, :, :new_pos, :],
                is_causal=False, enable_gqa=self.use_gqa,
            )

        out = triton_head_gate_transpose(out, self.head_gate(x))
        return self.proj(out)

    @torch.no_grad()
    def step_with_cache_static(self, x: torch.Tensor, cache: dict) -> torch.Tensor:
        """CUDA Graph uyumlu sıfır host-sync sabit-şekilli tek adım attention."""
        pos_t = cache["pos_t"]
        q_w = self.q_norm.weight if self.q_norm is not None else None
        k_w = self.k_norm.weight if self.k_norm is not None else None
        q, k, v = triton_qkv_qk_norm_rope(
            self.qkv(x), q_w, k_w, cache["rope_cos"], cache["rope_sin"],
            self.n_heads, self.n_kv_heads, partial_ratio=self.partial_ratio, eps=1e-6,
            pos_offset=pos_t,
        )

        if cache["type"] == "swa":
            W = cache["W"]
            slot = pos_t % W
            cache["k"].index_copy_(2, slot, k)
            cache["v"].index_copy_(2, slot, v)
            mask = (cache["arange"] <= pos_t).view(1, 1, 1, W)
            out = F.scaled_dot_product_attention(q, cache["k"], cache["v"], attn_mask=mask, enable_gqa=self.use_gqa)
        else:
            cap = cache["k"].size(2)
            slot = pos_t.clamp(max=cap - 1)
            cache["k"].index_copy_(2, slot, k)
            cache["v"].index_copy_(2, slot, v)
            mask = (cache["arange"] <= slot).view(1, 1, 1, cap)
            out = F.scaled_dot_product_attention(q, cache["k"], cache["v"], attn_mask=mask, enable_gqa=self.use_gqa)

        pos_t.add_(1)
        out = triton_head_gate_transpose(out, self.head_gate(x))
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
        self._cached_conv_w_rev = None

    def train(self, mode: bool = True):
        self._cached_conv_w_rev = None
        return super().train(mode)

    def _get_conv_w_rev(self, device):
        if (not self.training) and (not torch.is_grad_enabled()):
            c = self._cached_conv_w_rev
            if c is None or c.device != device:
                c = self.conv_w.flip(1).transpose(0, 1).float().unsqueeze(0).to(device=device).contiguous()
                self._cached_conv_w_rev = c
            return c
        return self.conv_w.flip(1).transpose(0, 1).float().unsqueeze(0)

    def forward(self, x: torch.Tensor, doc_id: torch.Tensor = None) -> torch.Tensor:
        v, gate = self.in_proj(x).chunk(2, dim=-1)
        if doc_id is None:
            y = triton_gated_shortconv(v, gate, self.conv_w)
            return self.out_proj(y)
        B, S, D = v.shape
        K = self.conv_w.size(1)
        vf = v.float()
        wf = self.conv_w.float()
        v_pad = F.pad(vf, (0, 0, K - 1, 0))
        d_pad = F.pad(doc_id, (K - 1, 0), value=-1)
        acc = vf * wf[:, 0].view(1, 1, D)
        for j in range(1, K):
            same = (d_pad[:, K - 1 - j : K - 1 - j + S] == doc_id).to(vf.dtype).unsqueeze(-1)
            acc = acc + (v_pad[:, K - 1 - j : K - 1 - j + S, :] * same) * wf[:, j].view(1, 1, D)
        y = (acc * F.silu(gate.float())).to(v.dtype)
        return self.out_proj(y)

    @torch.no_grad()
    def prefill_with_state(self, x: torch.Tensor):
        v, gate = self.in_proj(x).chunk(2, dim=-1)
        y = triton_gated_shortconv(v, gate, self.conv_w)
        out = self.out_proj(y)
        B, S, D = v.shape
        hist_len = self.conv_w.size(1) - 1
        if hist_len <= 0:
            hist = v.new_zeros((B, 0, D))
        elif S >= hist_len:
            hist = v[:, -hist_len:, :].contiguous()
        else:
            pad = v.new_zeros((B, hist_len - S, D))
            hist = torch.cat([pad, v], dim=1)
        return out, hist

    @torch.no_grad()
    def step_with_state(self, x: torch.Tensor, hist: torch.Tensor):
        v, gate = self.in_proj(x).chunk(2, dim=-1)
        if hist.size(1) > 0:
            window = torch.cat([hist, v], dim=1)
            new_hist = window[:, 1:, :]
        else:
            window = v
            new_hist = hist
        w_rev = self._get_conv_w_rev(x.device)
        acc = (window.float() * w_rev).sum(dim=1, keepdim=True)
        y = (acc * F.silu(gate.float())).to(x.dtype)
        return self.out_proj(y), new_hist

    @torch.no_grad()
    def step_with_state_inplace(self, x: torch.Tensor, hist: torch.Tensor):
        """CUDA Graph uyumlu yerinde ShortConv state güncellemesi (Triton tek-çekirdek)."""
        y = triton_shortconv_step_inplace(self.in_proj(x), hist, self.conv_w)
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
        detach_input: bool = True,
        foldable_ffn: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.cooldown_lambda = cooldown_lambda
        self.bias_lr = bias_lr
        self.use_dual_stream = use_dual_stream
        self.detach_input = detach_input
        self.fp4_qad = False

        # Shared Manager: 3 -> 2 Matris Katlamalı temiz global gradyan omurgası
        self.shared_manager = FoldableFFN(d_model, d_expert, foldable=foldable_ffn)

        # Cosine-Normalized Router + Learnable Scale (sınırlı logit -> dengeli bias & cooldown!)
        self.router = QADLinear(d_model * 2, num_experts, bias=False)
        self.log_scale = nn.Parameter(torch.tensor(math.log(4.0)))

        # DeepSeek-V4.1 Auxiliary-Loss-Free Dynamic Bias (gradyan ALMAZ!)
        self.register_buffer("expert_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.register_buffer("_accum_load", torch.zeros(num_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("last_expert_load", torch.full((num_experts,), top_k / num_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("bias_lr_t", torch.tensor(float(bias_lr), dtype=torch.float32), persistent=False)
        self._accum_steps = 0

        # 8 Routed Experts (Triton Sparse MoE için yığılmış ağırlıklar)
        self.W1 = nn.Parameter(torch.empty(num_experts, d_model, d_expert))
        self.W2 = nn.Parameter(torch.empty(num_experts, d_expert, d_model))
        nn.init.normal_(self.W1, std=1.0 / math.sqrt(d_model))
        nn.init.normal_(self.W2, std=1.0 / math.sqrt(d_expert))

        self.expert_gate = nn.Parameter(torch.tensor(0.5))
        self._aux_stream = None
        self._cached_W1 = None
        self._cached_W2 = None
        self._cached_router_wnorm = None

    def _invalidate_caches(self):
        self._cached_W1 = None
        self._cached_W2 = None
        self._cached_router_wnorm = None

    def train(self, mode: bool = True):
        self._invalidate_caches()
        return super().train(mode)

    def _get_expert_weights(self):
        if not self.fp4_qad:
            return self.W1, self.W2
        if (not self.training) and (not torch.is_grad_enabled()):
            if (
                self._cached_W1 is None
                or self._cached_W2 is None
                or self._cached_W1.device != self.W1.device
                or self._cached_W1.dtype != self.W1.dtype
            ):
                with torch.no_grad():
                    self._cached_W1 = triton_fp4_fakequant(self.W1)
                    self._cached_W2 = triton_fp4_fakequant(self.W2)
            return self._cached_W1, self._cached_W2
        return triton_fp4_fakequant(self.W1), triton_fp4_fakequant(self.W2)

    def _get_router_wnorm(self, target_dtype: torch.dtype):
        if (not self.training) and (not torch.is_grad_enabled()):
            c = self._cached_router_wnorm
            if c is None or c.device != self.router.weight.device or c.dtype != target_dtype:
                with torch.no_grad():
                    w_r = triton_fp4_fakequant(self.router.weight) if self.router.fp4_qad else self.router.weight
                    c = F.normalize(w_r.float(), dim=-1).to(target_dtype).contiguous()
                self._cached_router_wnorm = c
            return c
        w_r = triton_fp4_fakequant(self.router.weight) if self.router.fp4_qad else self.router.weight
        return F.normalize(w_r.float(), dim=-1).to(target_dtype)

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
        self.bias_lr_t = self.bias_lr_t.float()
        return self

    def set_bias_lr(self, lr: float):
        """CUDA-Graph-safe in-place MoE dynamic bias öğrenme oranı güncellemesi (cooldown)."""
        val = float(lr)
        self.bias_lr = val
        self.bias_lr_t.fill_(val)

    @torch.no_grad()
    def update_load_balance_bias(self):
        """DeepSeek-V4.1 Aux-Loss-Free: İki turun toplam yüküne göre bias güncelle (sıfır loss cezası!)."""
        if self._accum_steps == 0:
            return
        avg_load = self._accum_load / self._accum_steps
        self.last_expert_load.copy_(avg_load)
        target = self.top_k / self.num_experts
        # Aşırı yüklenen uzmana -gamma, az yüklenene +gamma (FP32 -> swamping yok!)
        delta = torch.sign(target - avg_load) * self.bias_lr_t
        self.expert_bias.add_(delta)
        self.expert_bias.clamp_(-4.0, 4.0)
        self._accum_load.zero_()
        self._accum_steps = 0

    def _compute_routing(self, x: torch.Tensor, step_emb: torch.Tensor, prev_probs: torch.Tensor = None):
        B, S, D = x.shape
        # Zero-Cat Router: (B, S, 2*D) FP32 kopyası açmadan ağırlığı [W_x, W_s] ayırıp ortak normla ölçekle (-36 MB!)
        w_norm = self._get_router_wnorm(x.dtype)
        w_x = w_norm[:, :D]
        w_s = w_norm[:, D:]

        x_sq = (x * x).sum(dim=-1, keepdim=True, dtype=torch.float32)
        s_in = step_emb if step_emb.dtype == x.dtype else step_emb.to(x.dtype)
        s_sq = (s_in * s_in).sum(dim=-1, keepdim=True, dtype=torch.float32)
        inv_norm = 1.0 / torch.sqrt(x_sq + s_sq).clamp(min=1e-12)

        dot_raw = (F.linear(x, w_x) + F.linear(s_in, w_s)).float()
        scale = torch.exp(self.log_scale.float()).clamp(1.0, 8.0)
        raw_logits = dot_raw * (inv_norm * scale)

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

    def forward(self, x: torch.Tensor, step_emb: torch.Tensor, prev_probs: torch.Tensor = None,
                valid_mask: torch.Tensor = None):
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
                counts = torch.zeros(self.num_experts, device=x.device, dtype=torch.float32)
                if valid_mask is not None:
                    weights = valid_mask.unsqueeze(-1).expand(B, S, self.top_k).reshape(-1).float()
                    denom = valid_mask.float().sum().clamp(min=1.0)
                    counts.scatter_add_(0, flat_ids, weights)
                    self._accum_load.add_(counts / denom)
                else:
                    ones = torch.ones(flat_ids.numel(), device=x.device, dtype=torch.float32)
                    counts.scatter_add_(0, flat_ids, ones)
                    self._accum_load.add_(counts / (B * S))
                self._accum_steps += 1

        # FP4 QAD aktifse uzman ağırlıklarına da Triton E2M1 uygula (eval'da baked cache!)
        W1, W2 = self._get_expert_weights()

        # Triton Sparse MoE (valid_mask != None iken sağ-pad slotları tamamen atlanır!)
        routed_flat = triton_sparse_moe(
            x.reshape(B * S, D).contiguous(),
            W1, W2,
            topk_ids.reshape(B * S, self.top_k),
            topk_w.reshape(B * S, self.top_k),
            detach_input=self.detach_input,
            valid_mask=valid_mask,
        )
        routed_out = routed_flat.view(B, S, D)

        return shared_out + self.expert_gate * routed_out, cur_probs

    @torch.no_grad()
    def step_single(self, x: torch.Tensor, step_emb: torch.Tensor, prev_probs: torch.Tensor = None):
        """B=1, S=1 streaming adımı: W1/W2 kopyalamadan doğrudan Triton MoE GEMV uygular."""
        assert x.size(0) == 1 and x.size(1) == 1
        shared_out = self.shared_manager(x)
        topk_ids, topk_w, cur_probs = self._compute_routing(x, step_emb, prev_probs)
        ids = topk_ids[0, 0]
        tw = topk_w[0, 0]
        W1, W2 = self._get_expert_weights()
        routed_out = triton_moe_step_single(x, W1, W2, ids, tw)
        return shared_out + self.expert_gate * routed_out, cur_probs


# =========================================================
# 6. Prelude / Postlude Bloğu (Global Attention + Sandwich Norm + Foldable FFN)
# =========================================================
class GlobalSandwichBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_seq: int,
                 use_post_norm: bool = True, foldable_ffn: bool = True,
                 n_kv_heads: int = None, use_qk_norm: bool = False, rope_theta: float = 10000.0):
        super().__init__()
        self.pre_norm1 = RMSNorm(d_model)
        self.attn = HeadWiseGatedAttention(
            d_model, n_heads, max_seq=max_seq, window_size=None,
            n_kv_heads=n_kv_heads, use_qk_norm=use_qk_norm, rope_theta=rope_theta,
        )
        self.post_norm1 = RMSNorm(d_model) if use_post_norm else nn.Identity()

        self.pre_norm2 = RMSNorm(d_model)
        self.ffn = FoldableFFN(d_model, d_ff, foldable=foldable_ffn)
        self.post_norm2 = RMSNorm(d_model) if use_post_norm else nn.Identity()

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
        x = x + self.post_norm1(self.attn(self.pre_norm1(x), attn_mask=attn_mask))
        x = x + self.post_norm2(self.ffn(self.pre_norm2(x)))
        return x

    @torch.no_grad()
    def prefill_with_cache(self, x: torch.Tensor, max_cache_len: int = None, shared_rope: tuple = None):
        attn_out, kv = self.attn.prefill_with_cache(
            self.pre_norm1(x), max_cache_len=max_cache_len, shared_rope=shared_rope
        )
        x = x + self.post_norm1(attn_out)
        x = x + self.post_norm2(self.ffn(self.pre_norm2(x)))
        return x, kv

    @torch.no_grad()
    def step_with_cache(self, x: torch.Tensor, kv: dict) -> torch.Tensor:
        attn_out = self.attn.step_with_cache(self.pre_norm1(x), kv)
        x = x + self.post_norm1(attn_out)
        x = x + self.post_norm2(self.ffn(self.pre_norm2(x)))
        return x

    @torch.no_grad()
    def step_with_cache_static(self, x: torch.Tensor, kv: dict) -> torch.Tensor:
        attn_out = self.attn.step_with_cache_static(self.pre_norm1(x), kv)
        x = x + self.post_norm1(attn_out)
        x = x + self.post_norm2(self.ffn(self.pre_norm2(x)))
        return x


# =========================================================
# 7. Looped Core Bloğu (3 Katmanlı Token-Mixer: ShortConv -> ShortConv -> Dar SWA)
#    + Hiyerarşik Triton Sparse MoE + Cross-Pass Message Gate
# =========================================================
class LoopedCoreBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_expert: int, num_experts: int,
                 top_k: int, max_patches: int, swa_window: int = 32,
                 use_second_conv: bool = True, use_cross_pass_gate: bool = True,
                 detach_moe_input: bool = True, use_post_norm: bool = True,
                 foldable_ffn: bool = True, n_kv_heads: int = None,
                 use_qk_norm: bool = False, rope_theta: float = 10000.0):
        super().__init__()
        # 1) Gated ShortConv #1 (cache'siz)
        self.n_c1_in = RMSNorm(d_model)
        self.conv1 = GatedShortConvLayer(d_model, kernel_size=7)
        self.n_c1_out = RMSNorm(d_model) if use_post_norm else nn.Identity()

        # 2) Opsiyonel Gated ShortConv #2 (v1.1 açık, v2 sadeleştirmede kapalı)
        if use_second_conv:
            self.n_c2_in = RMSNorm(d_model)
            self.conv2 = GatedShortConvLayer(d_model, kernel_size=7)
            self.n_c2_out = RMSNorm(d_model) if use_post_norm else nn.Identity()
        else:
            self.n_c2_in = None
            self.conv2 = None
            self.n_c2_out = None

        # 3) Dar SWA (Global KV-Cache YOK!)
        self.n_swa_in = RMSNorm(d_model)
        self.swa = HeadWiseGatedAttention(
            d_model, n_heads, max_seq=max_patches, window_size=swa_window,
            n_kv_heads=n_kv_heads, use_qk_norm=use_qk_norm, rope_theta=rope_theta,
        )
        self.n_swa_out = RMSNorm(d_model) if use_post_norm else nn.Identity()

        # Hiyerarşik Triton Sparse MoE
        self.n_moe_in = RMSNorm(d_model)
        self.moe = HierarchicalLoopedMoE(
            d_model, d_expert, num_experts=num_experts, top_k=top_k,
            cooldown_lambda=0.4, bias_lr=5e-3, use_dual_stream=True,
            detach_input=detach_moe_input, foldable_ffn=foldable_ffn,
        )
        self.n_moe_out = RMSNorm(d_model) if use_post_norm else nn.Identity()

        # Opsiyonel Cross-Pass Message Gate (v1.1 açık, v2 sadeleştirmede kapalı)
        self.cross_pass_gate = QADLinear(d_model * 2, d_model, bias=False) if use_cross_pass_gate else None

    def forward(self, x: torch.Tensor, step_emb: torch.Tensor,
                prev_state: torch.Tensor = None, prev_probs: torch.Tensor = None,
                valid_mask: torch.Tensor = None,
                doc_id: torch.Tensor = None, attn_mask: torch.Tensor = None):
        if prev_state is not None and self.cross_pass_gate is not None:
            g_msg = torch.sigmoid(self.cross_pass_gate(torch.cat([x, prev_state], dim=-1)).float()).to(x.dtype)
            x = x + 0.25 * g_msg * prev_state

        x = x + self.n_c1_out(self.conv1(self.n_c1_in(x + step_emb), doc_id=doc_id))
        if self.conv2 is not None:
            x = x + self.n_c2_out(self.conv2(self.n_c2_in(x), doc_id=doc_id))
        x = x + self.n_swa_out(self.swa(self.n_swa_in(x), attn_mask=attn_mask))

        moe_out, cur_probs = self.moe(self.n_moe_in(x), step_emb, prev_probs=prev_probs, valid_mask=valid_mask)
        x = x + self.n_moe_out(moe_out)
        return x, cur_probs

    @torch.no_grad()
    def prefill_with_cache(self, x: torch.Tensor, step_emb: torch.Tensor,
                           prev_state: torch.Tensor = None, prev_probs: torch.Tensor = None,
                           shared_rope: tuple = None):
        if prev_state is not None and self.cross_pass_gate is not None:
            g_msg = torch.sigmoid(self.cross_pass_gate(torch.cat([x, prev_state], dim=-1)).float()).to(x.dtype)
            x = x + 0.25 * g_msg * prev_state

        c1, h1 = self.conv1.prefill_with_state(self.n_c1_in(x + step_emb))
        x = x + self.n_c1_out(c1)
        loop_cache = {"conv1": h1}
        if self.conv2 is not None:
            c2, h2 = self.conv2.prefill_with_state(self.n_c2_in(x))
            x = x + self.n_c2_out(c2)
            loop_cache["conv2"] = h2
        sa, swa_kv = self.swa.prefill_with_cache(self.n_swa_in(x), shared_rope=shared_rope)
        x = x + self.n_swa_out(sa)
        loop_cache["swa"] = swa_kv

        moe_out, cur_probs = self.moe(self.n_moe_in(x), step_emb, prev_probs=prev_probs, valid_mask=None)
        x = x + self.n_moe_out(moe_out)
        return x, cur_probs, loop_cache

    @torch.no_grad()
    def step_with_cache(self, x: torch.Tensor, step_emb: torch.Tensor, loop_cache: dict,
                        prev_state: torch.Tensor = None, prev_probs: torch.Tensor = None):
        if prev_state is not None and self.cross_pass_gate is not None:
            g_msg = torch.sigmoid(self.cross_pass_gate(torch.cat([x, prev_state], dim=-1)).float()).to(x.dtype)
            x = x + 0.25 * g_msg * prev_state

        c1, loop_cache["conv1"] = self.conv1.step_with_state(self.n_c1_in(x + step_emb), loop_cache["conv1"])
        x = x + self.n_c1_out(c1)
        if self.conv2 is not None:
            c2, loop_cache["conv2"] = self.conv2.step_with_state(self.n_c2_in(x), loop_cache["conv2"])
            x = x + self.n_c2_out(c2)
        sa = self.swa.step_with_cache(self.n_swa_in(x), loop_cache["swa"])
        x = x + self.n_swa_out(sa)

        moe_out, cur_probs = self.moe.step_single(self.n_moe_in(x), step_emb, prev_probs=prev_probs)
        x = x + self.n_moe_out(moe_out)
        return x, cur_probs

    @torch.no_grad()
    def step_with_cache_static(self, x: torch.Tensor, step_emb: torch.Tensor, loop_cache: dict,
                               prev_state: torch.Tensor = None, prev_probs: torch.Tensor = None):
        if prev_state is not None and self.cross_pass_gate is not None:
            g_msg = torch.sigmoid(self.cross_pass_gate(torch.cat([x, prev_state], dim=-1)).float()).to(x.dtype)
            x = x + 0.25 * g_msg * prev_state

        c1 = self.conv1.step_with_state_inplace(self.n_c1_in(x + step_emb), loop_cache["conv1"])
        x = x + self.n_c1_out(c1)
        if self.conv2 is not None:
            c2 = self.conv2.step_with_state_inplace(self.n_c2_in(x), loop_cache["conv2"])
            x = x + self.n_c2_out(c2)
        sa = self.swa.step_with_cache_static(self.n_swa_in(x), loop_cache["swa"])
        x = x + self.n_swa_out(sa)

        moe_out, cur_probs = self.moe.step_single(self.n_moe_in(x), step_emb, prev_probs=prev_probs)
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
            if isinstance(m, QADLinear):
                m.fp4_qad = enabled
                m._cached_fp4_w = None
            elif isinstance(m, HierarchicalLoopedMoE):
                m.fp4_qad = enabled
                m._invalidate_caches()

    def enable_fp8_training(self, mode: str = "auto") -> str:
        """Donanim-algilamali Rowwise FP8 egitim (E4M3 fwd / E5M2 bwd) modunu acar."""
        try:
            dev = next(self.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
        eff = detect_torch_fp8_mode(dev, mode)
        active = eff != "off"
        for name, m in self.named_modules():
            if isinstance(m, QADLinear):
                is_sensitive = name.endswith("head_gate")
                aligned = (
                    (not is_sensitive)
                    and m.in_features >= 16 and m.out_features >= 16
                    and (m.in_features % 16 == 0) and (m.out_features % 16 == 0)
                )
                m.fp8_train = active and aligned
                m._fp8_mode = eff if (active and aligned) else "off"
        return eff

    def update_moe_biases(self):
        self.core.moe.update_load_balance_bias()

    def set_moe_bias_lr(self, lr: float):
        self.core.moe.set_bias_lr(lr)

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
