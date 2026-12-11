"""
TAI-SLM v1.1 & v2 Saf JAX / XLA (TPU v6e / GPU / CPU) Motoru.
- Sıfır Flax / Optax / PyTorch bağımlılığı.
- Sabit şekilli JIT: jax.nn.dot_product_attention (Global + Dar SWA),
  jax.lax.ragged_dot (Sparse MoE + stop_gradient), jax.lax.associative_scan (H-Net EMA),
  Bit-Seviyesi Stochastic Rounding Muon Hybrid + v1.1 Katlama / v2 Tek-Fazlı Plain 2L + Pre-Norm.
"""

import math
from dataclasses import dataclass, asdict
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp


def compute_m_cap(seq_len: int, target_ratio: float, cap_factor: float = 1.5, align: int = 64) -> int:
    """XLA/TPU MXU ve CUDA Graph uyumlu statik chunk tavan kapasitesi (64/128 hizalı)."""
    raw = math.ceil((seq_len / float(target_ratio)) * float(cap_factor))
    aligned = ((raw + align - 1) // align) * align
    return max(1, min(seq_len, aligned))


@dataclass(frozen=True)
class JaxV1Config:
    """TAI-SLM v1.1 yapılandırması (16-Byte BLT + 2-Tur Looped MoE)."""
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
    mtp_depth: int = 3

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class JaxV2Config:
    """TAI-SLM v2 yapılandırması (Rekürsif H-Net Dynamic Chunking + 2-Tur Looped MoE)."""
    vocab_size: int = 256
    seq_len: int = 512
    target_ratios: tuple = (4.0,)
    cap_factor: float = 1.5
    ratio_loss_weight: float = 0.03
    d_local: int = 192
    d_global: int = 256
    n_heads: int = 4
    n_kv_heads: int = None
    d_expert: int = 512
    num_experts: int = 8
    top_k: int = 2
    num_loops: int = 2
    mtp_depth: int = 3
    local_layers: int = 2
    chunk_mtp_weight: float = 0.20
    chunk_mtp_horizons: int = 2
    chunk_mtp_bytes: int = 4
    use_second_conv: bool = False
    use_cross_pass_gate: bool = False
    detach_moe_input: bool = False
    use_post_norm: bool = False
    use_foldable_ffn: bool = False
    use_qk_norm: bool = False
    rope_theta: float = 10000.0
    swa_window: int = 32
    num_core_layers: int = 1
    num_global_layers: int = 2
    grad_checkpoint: bool = False
    eos_id: int = None

    def __post_init__(self):
        if isinstance(self.target_ratios, str):
            parts = [s.strip() for s in self.target_ratios.split(",") if s.strip()]
            object.__setattr__(self, "target_ratios", tuple(float(p) for p in parts))
        else:
            object.__setattr__(self, "target_ratios", tuple(float(r) for r in self.target_ratios))
        assert len(self.target_ratios) >= 1
        assert all(r > 1.0 for r in self.target_ratios)
        if self.n_kv_heads is not None:
            object.__setattr__(self, "n_kv_heads", int(self.n_kv_heads))
            assert self.n_kv_heads >= 1 and self.n_heads % self.n_kv_heads == 0
        object.__setattr__(self, "rope_theta", float(self.rope_theta))
        object.__setattr__(self, "swa_window", int(self.swa_window))
        object.__setattr__(self, "num_core_layers", int(self.num_core_layers))
        object.__setattr__(self, "num_global_layers", int(self.num_global_layers))
        assert self.swa_window >= 1
        assert self.num_core_layers >= 1
        assert self.num_global_layers >= 2 and self.num_global_layers % 2 == 0
        if self.eos_id is not None:
            eid = int(self.eos_id)
            if eid < 0:
                object.__setattr__(self, "eos_id", None)
            else:
                assert 0 <= eid < self.vocab_size
                object.__setattr__(self, "eos_id", eid)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["target_ratios"] = list(self.target_ratios)
        return d


def _coerce_cfg(version: str, config, **overrides):
    ver = str(version).lower().strip()
    is_v2 = ver in ("v2", "v2.0", "2")
    cls = JaxV2Config if is_v2 else JaxV1Config
    if config is None:
        base = cls().to_dict()
    elif hasattr(config, "to_dict"):
        base = dict(config.to_dict())
    elif isinstance(config, dict):
        base = dict(config)
    else:
        raise TypeError(f"Geçersiz config tipi: {type(config)}")

    allowed = set(cls.__dataclass_fields__.keys())
    clean = {k: v for k, v in base.items() if k in allowed}
    for k, v in overrides.items():
        if v is not None and k in allowed:
            clean[k] = v
    return cls(**clean)


# =========================================================
# 1. XLA Temel Primitifler: RMSNorm, Partial RoPE, ShortConv, EMA, Sparse MoE
# =========================================================
def _linear(x: jnp.ndarray, w: jnp.ndarray) -> jnp.ndarray:
    """PyTorch F.linear(x, w) ile birebir düzen: w shape (out, in)."""
    return jnp.einsum("...i,oi->...o", x, w)


_FP8_E4M3_MAX_JAX = 448.0
_FP8_E5M2_MAX_JAX = 57344.0


def detect_jax_fp8_mode(requested: str = "auto") -> str:
    """Donanim-algilamali JAX/XLA Rowwise FP8 modu (TPU v6e+ & NVIDIA SM>=8.9; TPU v5e BF16 kalir)."""
    req = str(requested).lower().strip()
    if req in ("off", "false", "0", "none"):
        return "off"
    if req in ("on", "true", "1", "emulate"):
        return "rowwise"
    if req != "auto":
        raise ValueError(f"Gecersiz fp8 modu: {requested!r} ('auto', 'on', 'off', 'emulate' olmali)")
    try:
        dev = jax.devices()[0]
        plat = str(getattr(dev, "platform", "")).lower()
        kind = str(getattr(dev, "device_kind", "")).lower()
    except Exception:
        return "off"
    if plat == "tpu" and any(tag in kind for tag in ("v6", "trillium", "v7", "ironwood")):
        return "rowwise"
    if plat == "gpu" and any(
        tag in kind for tag in (
            "h100", "h200", "b100", "b200", "gb200", "l4", "l40",
            "4090", "4080", "4070", "4060", "5090", "5080", "5070",
            "rtx 40", "rtx 50", "ada", "hopper", "blackwell",
        )
    ):
        return "rowwise"
    return "off"


def _fp8_rowwise_mm_impl(x_2d: jnp.ndarray, w_2d: jnp.ndarray) -> jnp.ndarray:
    sx = jnp.maximum(jnp.max(jnp.abs(x_2d), axis=-1, keepdims=True).astype(jnp.float32) / _FP8_E4M3_MAX_JAX, 1e-12)
    x_q = jnp.clip(x_2d.astype(jnp.float32) / sx, -_FP8_E4M3_MAX_JAX, _FP8_E4M3_MAX_JAX).astype(jnp.float8_e4m3fn)
    sw = jnp.maximum(jnp.max(jnp.abs(w_2d), axis=-1, keepdims=True).astype(jnp.float32) / _FP8_E4M3_MAX_JAX, 1e-12)
    w_q = jnp.clip(w_2d.astype(jnp.float32) / sw, -_FP8_E4M3_MAX_JAX, _FP8_E4M3_MAX_JAX).astype(jnp.float8_e4m3fn)
    mm = jax.lax.dot_general(x_q, w_q, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
    return (mm * (sx * sw.T)).astype(x_2d.dtype)


@jax.custom_vjp
def _fp8_rowwise_mm_jax(x_2d: jnp.ndarray, w_2d: jnp.ndarray) -> jnp.ndarray:
    return _fp8_rowwise_mm_impl(x_2d, w_2d)


def _fp8_mm_fwd(x_2d: jnp.ndarray, w_2d: jnp.ndarray):
    return _fp8_rowwise_mm_impl(x_2d, w_2d), (x_2d, w_2d)


def _fp8_mm_bwd(res, dy_2d: jnp.ndarray):
    x_2d, w_2d = res
    s_dy = jnp.maximum(jnp.max(jnp.abs(dy_2d), axis=-1, keepdims=True).astype(jnp.float32) / _FP8_E5M2_MAX_JAX, 1e-12)
    dy_q = jnp.clip(dy_2d.astype(jnp.float32) / s_dy, -_FP8_E5M2_MAX_JAX, _FP8_E5M2_MAX_JAX).astype(jnp.float8_e5m2)
    s_wt = jnp.maximum(jnp.max(jnp.abs(w_2d), axis=0, keepdims=True).astype(jnp.float32) / _FP8_E4M3_MAX_JAX, 1e-12)
    w_col_q = jnp.clip(w_2d.astype(jnp.float32) / s_wt, -_FP8_E4M3_MAX_JAX, _FP8_E4M3_MAX_JAX).astype(jnp.float8_e4m3fn)
    dx = (
        jax.lax.dot_general(dy_q, w_col_q, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        * (s_dy * s_wt)
    ).astype(x_2d.dtype)

    s_dyt = jnp.maximum(jnp.max(jnp.abs(dy_2d), axis=0, keepdims=True).astype(jnp.float32) / _FP8_E5M2_MAX_JAX, 1e-12)
    dy_col_q = jnp.clip(dy_2d.astype(jnp.float32) / s_dyt, -_FP8_E5M2_MAX_JAX, _FP8_E5M2_MAX_JAX).astype(jnp.float8_e5m2)
    s_xt = jnp.maximum(jnp.max(jnp.abs(x_2d), axis=0, keepdims=True).astype(jnp.float32) / _FP8_E4M3_MAX_JAX, 1e-12)
    x_col_q = jnp.clip(x_2d.astype(jnp.float32) / s_xt, -_FP8_E4M3_MAX_JAX, _FP8_E4M3_MAX_JAX).astype(jnp.float8_e4m3fn)
    dw = (
        jax.lax.dot_general(dy_col_q, x_col_q, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        * (s_dyt.T * s_xt)
    ).astype(w_2d.dtype)
    return dx, dw


_fp8_rowwise_mm_jax.defvjp(_fp8_mm_fwd, _fp8_mm_bwd)


def fp8_rowwise_linear_jax(x: jnp.ndarray, w: jnp.ndarray) -> jnp.ndarray:
    """Saf JAX/XLA Rowwise FP8 Linear: Fwd E4M3 x E4M3, Bwd E5M2 x E4M3."""
    k_dim = x.shape[-1]
    n_dim = w.shape[0]
    x_2d = x.reshape(-1, k_dim)
    m_dim = x_2d.shape[0]
    if m_dim < 16 or k_dim < 16 or n_dim < 16 or (m_dim % 16 != 0) or (k_dim % 16 != 0) or (n_dim % 16 != 0):
        return _linear(x, w)
    return _fp8_rowwise_mm_jax(x_2d, w).reshape(*x.shape[:-1], n_dim)


def _linear_q(x: jnp.ndarray, w: jnp.ndarray, fp8_train: bool = False) -> jnp.ndarray:
    if fp8_train:
        return fp8_rowwise_linear_jax(x, w)
    return _linear(x, w)


def rms_norm(x: jnp.ndarray, weight: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    orig_dtype = x.dtype
    xf = x.astype(jnp.float32)
    norm = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (norm * weight.astype(jnp.float32)).astype(orig_dtype)


def _opt_norm(x: jnp.ndarray, p: dict, key: str) -> jnp.ndarray:
    return rms_norm(x, p[key]["weight"]) if key in p else x


def build_rope_cache(max_seq: int, head_dim: int, base: float = 10000.0):
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (jnp.arange(0, half, dtype=jnp.float32) / float(half)))
    t = jnp.arange(max_seq, dtype=jnp.float32)
    freqs = jnp.outer(t, inv_freq)  # (S, half)
    return jnp.cos(freqs)[None, :, None, :], jnp.sin(freqs)[None, :, None, :]


def apply_rotary_emb(x: jnp.ndarray, cos: jnp.ndarray, sin: jnp.ndarray, partial_ratio: float = 1.0) -> jnp.ndarray:
    """x shape: (B, S, H, head_dim), cos/sin shape: (1, max_seq, 1, head_dim//2)."""
    head_dim = x.shape[-1]
    rot_dim = (int(head_dim * partial_ratio) // 2) * 2
    if rot_dim == 0:
        return x

    x_rot = x[..., :rot_dim]
    x_pass = x[..., rot_dim:]
    half = rot_dim // 2
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    S = x.shape[1]
    c = cos[:, :S, :, :half].astype(x.dtype)
    s = sin[:, :S, :, :half].astype(x.dtype)
    out_rot = jnp.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)
    return jnp.concatenate([out_rot, x_pass], axis=-1) if rot_dim < head_dim else out_rot


def jax_gated_shortconv(x: jnp.ndarray, gate: jnp.ndarray, w: jnp.ndarray, doc_id: jnp.ndarray = None) -> jnp.ndarray:
    """
    Nedensel depthwise ShortConv (k=7) + SiLU Gate (opsiyonel doc_id doküman sınırı maskeli).
    x, gate: (B, S, D), w: (D, K) — j=0 şu anki byte, j=K-1 en eski byte.
    """
    _, S, D = x.shape
    K = w.shape[1]
    xf = x.astype(jnp.float32)
    if doc_id is None:
        w_conv = w[:, ::-1][:, None, :].astype(jnp.float32)
        acc = jax.lax.conv_general_dilated(
            xf,
            w_conv,
            window_strides=(1,),
            padding=((K - 1, 0),),
            dimension_numbers=("NWC", "OIW", "NWC"),
            feature_group_count=D,
        )
    else:
        wf = w.astype(jnp.float32)
        x_pad = jnp.pad(xf, ((0, 0), (K - 1, 0), (0, 0)))
        d_pad = jnp.pad(doc_id, ((0, 0), (K - 1, 0)), constant_values=-1)
        acc = xf * wf[:, 0][None, None, :]
        for j in range(1, K):
            same = (d_pad[:, K - 1 - j : K - 1 - j + S] == doc_id).astype(jnp.float32)[..., None]
            acc = acc + (x_pad[:, K - 1 - j : K - 1 - j + S, :] * same) * wf[:, j][None, None, :]
    gf = gate.astype(jnp.float32)
    y = acc * (gf * jax.nn.sigmoid(gf))
    return y.astype(x.dtype)


def jax_causal_ema_scan(x: jnp.ndarray, p: jnp.ndarray) -> jnp.ndarray:
    """
    H-Net Smoothing Module: O(log M) paralel jax.lax.associative_scan (FP32 akümülatör).
      o_bar[0] = x[0],  o_bar[m] = p[m]*x[m] + (1 - p[m])*o_bar[m-1]  (dP[:, 0] == 0)
    """
    if p.ndim == 3 and p.shape[-1] == 1:
        p = p[..., 0]
    M = x.shape[1]
    if M <= 1:
        return x

    xf = x.astype(jnp.float32)
    pf = p.astype(jnp.float32)[..., None].at[:, 0, :].set(1.0)
    a = 1.0 - pf         # (B, M, 1)
    b = pf * xf          # (B, M, D)

    def _combine(prev, curr):
        a_prev, b_prev = prev
        a_curr, b_curr = curr
        return a_curr * a_prev, a_curr * b_prev + b_curr

    _, y = jax.lax.associative_scan(_combine, (a, b), axis=1)
    return y.astype(x.dtype)


def jax_sparse_moe(
    x: jnp.ndarray,
    W1: jnp.ndarray,
    W2: jnp.ndarray,
    topk_ids: jnp.ndarray,
    topk_weights: jnp.ndarray,
    detach_input: bool = True,
    valid_mask: jnp.ndarray = None,
) -> jnp.ndarray:
    """
    TPU MXU ve GPU için padding'siz jax.lax.ragged_dot Sparse Top-K MoE.
    valid_mask verildiğinde sağ-dolgu (pad) token'lar çöp kovasına (E) yönlendirilip %0 FLOP ile atlanır.
    detach_input=True -> jax.lax.stop_gradient(x) (uzmanlardan alt katmana dX=0).
    """
    N, D = x.shape
    E, _, _ = W1.shape
    K = topk_ids.shape[1]

    x_in = jax.lax.stop_gradient(x) if detach_input else x
    flat_e = topk_ids.reshape(-1)
    if valid_mask is not None:
        vm_flat = jnp.repeat(valid_mask.reshape(-1).astype(jnp.bool_), K)
        flat_e = jnp.where(vm_flat, flat_e, jnp.asarray(E, dtype=flat_e.dtype))
    order = jnp.argsort(flat_e, stable=True)
    tok_idx = jnp.repeat(jnp.arange(N, dtype=jnp.int32), K)[order]
    group_sizes = jnp.bincount(flat_e, length=E).astype(jnp.int32)

    x_sorted = x_in[tok_idx]
    z1 = jax.lax.ragged_dot(x_sorted, W1, group_sizes, preferred_element_type=jnp.float32)
    h = jax.nn.silu(z1).astype(x.dtype)
    y_sorted = jax.lax.ragged_dot(h, W2, group_sizes, preferred_element_type=jnp.float32).astype(x.dtype)
    if valid_mask is not None:
        n_valid_slots = jnp.sum(group_sizes)
        valid_sorted = jnp.arange(N * K, dtype=jnp.int32) < n_valid_slots
        y_sorted = jnp.where(valid_sorted[:, None], y_sorted, jnp.asarray(0.0, dtype=y_sorted.dtype))

    y_slots = jnp.zeros_like(y_sorted).at[order].set(y_sorted).reshape(N, K, D)
    out = jnp.sum(y_slots.astype(jnp.float32) * topk_weights.astype(jnp.float32)[..., None], axis=1)
    return out.astype(x.dtype)


# =========================================================
# 2. Blok Uygulamaları (FoldableFFN, GatedAttn, Conv, Core)
# =========================================================
def _jax_plain_2l_ffn_raw(x: jnp.ndarray, w1: jnp.ndarray, w_down: jnp.ndarray, fp8_train: bool = False) -> jnp.ndarray:
    """Plain 2L-FFN: XLA remat politikasıyla h1=silu(z1) HBM'de saklanmaz."""
    return _linear_q(jax.nn.silu(_linear_q(x, w1, fp8_train)), w_down, fp8_train)


_jax_plain_2l_ffn = jax.checkpoint(
    lambda x_, w1_, wd_: _jax_plain_2l_ffn_raw(x_, w1_, wd_, fp8_train=False),
    policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable,
)
_jax_plain_2l_ffn_fp8 = jax.checkpoint(
    lambda x_, w1_, wd_: _jax_plain_2l_ffn_raw(x_, w1_, wd_, fp8_train=True),
    policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable,
)


def jax_foldable_ffn(
    x: jnp.ndarray, p: dict, alpha: jax.Array, use_ffn_remat: bool = True, fp8_train: bool = False
) -> jnp.ndarray:
    if "w_down_folded" in p:
        if use_ffn_remat:
            fn = _jax_plain_2l_ffn_fp8 if fp8_train else _jax_plain_2l_ffn
            return fn(x, p["w1"]["weight"], p["w_down_folded"]["weight"])
        return _jax_plain_2l_ffn_raw(x, p["w1"]["weight"], p["w_down_folded"]["weight"], fp8_train=fp8_train)
    h1 = jax.nn.silu(_linear_q(x, p["w1"]["weight"], fp8_train))
    z2 = _linear_q(h1, p["w2"]["weight"], fp8_train)
    a = jnp.asarray(alpha, dtype=z2.dtype)
    h2 = a * jax.nn.silu(z2) + (jnp.asarray(1.0, dtype=z2.dtype) - a) * z2
    return _linear_q(h2, p["w3"]["weight"], fp8_train)


def _project_qkv_jax(x: jnp.ndarray, p: dict, n_heads: int, n_kv_heads: int = None, fp8_train: bool = False):
    B, S, D = x.shape
    head_dim = D // n_heads
    n_kv = n_heads if n_kv_heads is None else int(n_kv_heads)
    q_dim = D
    kv_dim = n_kv * head_dim
    qkv = _linear_q(x, p["qkv"]["weight"], fp8_train)
    q = qkv[..., :q_dim].reshape(B, S, n_heads, head_dim)
    k = qkv[..., q_dim : q_dim + kv_dim].reshape(B, S, n_kv, head_dim)
    v = qkv[..., q_dim + kv_dim :].reshape(B, S, n_kv, head_dim)
    if "q_norm" in p:
        q = rms_norm(q, p["q_norm"]["weight"])
        k = rms_norm(k, p["k_norm"]["weight"])
    return q, k, v


def jax_head_wise_gated_attention(
    x: jnp.ndarray,
    p: dict,
    n_heads: int,
    window_size: int = None,
    rope_cache: tuple = None,
    n_kv_heads: int = None,
    rope_theta: float = 10000.0,
    fp8_train: bool = False,
    attn_mask: jnp.ndarray = None,
) -> jnp.ndarray:
    B, S, D = x.shape
    head_dim = D // n_heads
    partial_ratio = 1.0 if window_size is not None else 0.5
    cos, sin = rope_cache if rope_cache is not None else build_rope_cache(S, head_dim, base=rope_theta)

    q, k, v = _project_qkv_jax(x, p, n_heads, n_kv_heads=n_kv_heads, fp8_train=fp8_train)
    q = apply_rotary_emb(q, cos, sin, partial_ratio=partial_ratio)
    k = apply_rotary_emb(k, cos, sin, partial_ratio=partial_ratio)

    if attn_mask is not None:
        out = jax.nn.dot_product_attention(q, k, v, mask=attn_mask)
    elif window_size is not None and window_size < S:
        out = jax.nn.dot_product_attention(
            q, k, v, is_causal=True, local_window_size=(window_size - 1, 0)
        )
    else:
        out = jax.nn.dot_product_attention(q, k, v, is_causal=True)

    gate = jax.nn.sigmoid(_linear(x, p["head_gate"]["weight"]).astype(jnp.float32)).astype(x.dtype)[..., None]
    out = (out * gate).reshape(B, S, D)
    return _linear_q(out, p["proj"]["weight"], fp8_train)


def jax_gated_shortconv_layer(
    x: jnp.ndarray, p: dict, fp8_train: bool = False, doc_id: jnp.ndarray = None
) -> jnp.ndarray:
    in_proj = _linear_q(x, p["in_proj"]["weight"], fp8_train)
    v, gate = jnp.split(in_proj, 2, axis=-1)
    y = jax_gated_shortconv(v, gate, p["conv_w"], doc_id=doc_id)
    return _linear_q(y, p["out_proj"]["weight"], fp8_train)


def jax_local_byte_block(
    x: jnp.ndarray,
    p: dict,
    n_heads: int,
    swa_window: int,
    alpha: jax.Array,
    rope_cache: tuple = None,
    fp8_train: bool = False,
) -> jnp.ndarray:
    x = x + jax_head_wise_gated_attention(
        rms_norm(x, p["n1"]["weight"]), p["attn"], n_heads, window_size=swa_window, rope_cache=rope_cache,
        fp8_train=fp8_train,
    )
    x = x + jax_foldable_ffn(rms_norm(x, p["n2"]["weight"]), p["ffn"], alpha, fp8_train=fp8_train)
    return x


def jax_local_conv_block(
    x: jnp.ndarray,
    p: dict,
    alpha: jax.Array,
    use_ffn_remat: bool = True,
    fp8_train: bool = False,
    doc_id: jnp.ndarray = None,
) -> jnp.ndarray:
    x = x + jax_gated_shortconv_layer(rms_norm(x, p["n1"]["weight"]), p["conv"], fp8_train=fp8_train, doc_id=doc_id)
    x = x + jax_foldable_ffn(rms_norm(x, p["n2"]["weight"]), p["ffn"], alpha, use_ffn_remat=use_ffn_remat, fp8_train=fp8_train)
    return x


_jax_local_conv_block_ckpt = jax.checkpoint(
    lambda x_, p_, a_, d_=None: jax_local_conv_block(x_, p_, a_, use_ffn_remat=False, fp8_train=False, doc_id=d_)
)
_jax_local_conv_block_ckpt_fp8 = jax.checkpoint(
    lambda x_, p_, a_, d_=None: jax_local_conv_block(x_, p_, a_, use_ffn_remat=False, fp8_train=True, doc_id=d_)
)


def jax_global_sandwich_block(
    x: jnp.ndarray,
    p: dict,
    n_heads: int,
    alpha: jax.Array,
    rope_cache: tuple = None,
    n_kv_heads: int = None,
    rope_theta: float = 10000.0,
    use_ffn_remat: bool = True,
    fp8_train: bool = False,
    attn_mask: jnp.ndarray = None,
) -> jnp.ndarray:
    h_attn = jax_head_wise_gated_attention(
        rms_norm(x, p["pre_norm1"]["weight"]), p["attn"], n_heads, window_size=None,
        rope_cache=rope_cache, n_kv_heads=n_kv_heads, rope_theta=rope_theta,
        fp8_train=fp8_train, attn_mask=attn_mask,
    )
    x = x + _opt_norm(h_attn, p, "post_norm1")
    h_ffn = jax_foldable_ffn(
        rms_norm(x, p["pre_norm2"]["weight"]), p["ffn"], alpha,
        use_ffn_remat=use_ffn_remat, fp8_train=fp8_train,
    )
    x = x + _opt_norm(h_ffn, p, "post_norm2")
    return x


def jax_hierarchical_moe(
    x: jnp.ndarray,
    step_emb: jnp.ndarray,
    p: dict,
    s: dict,
    alpha: jax.Array,
    num_experts: int,
    top_k: int,
    prev_probs: jnp.ndarray = None,
    valid_mask: jnp.ndarray = None,
    cooldown_lambda: float = 0.4,
    detach_input: bool = True,
    use_ffn_remat: bool = True,
    fp8_train: bool = False,
):
    B, S, D = x.shape
    shared_out = jax_foldable_ffn(x, p["shared_manager"], alpha, use_ffn_remat=use_ffn_remat, fp8_train=fp8_train)

    # Zero-Cat Router: (B, S, 2*D) FP32 kopyası açmadan ağırlığı [W_x, W_s] ayırıp ortak normla ölçekle
    rw = p["router"]["weight"].astype(jnp.float32)
    rw_norm = rw * jax.lax.rsqrt(jnp.sum(rw * rw, axis=-1, keepdims=True) + 1e-12)
    w_x = rw_norm[:, :D]
    w_s = rw_norm[:, D:]
    xf = x.astype(jnp.float32)
    sf = step_emb.astype(jnp.float32)
    x_sq = jnp.sum(xf * xf, axis=-1, keepdims=True)
    s_sq = jnp.sum(sf * sf, axis=-1, keepdims=True)
    inv_norm = jax.lax.rsqrt(x_sq + s_sq + 1e-12)
    scale = jnp.clip(jnp.exp(p["log_scale"].astype(jnp.float32)), 1.0, 8.0)
    raw_logits = (_linear(xf, w_x) + _linear(sf, w_s)) * (inv_norm * scale)

    sel_logits = raw_logits + s["expert_bias"].astype(jnp.float32)[None, None, :]
    if prev_probs is not None:
        sel_logits = sel_logits - cooldown_lambda * prev_probs

    probs = jax.nn.softmax(raw_logits, axis=-1)
    sel_probs = jax.nn.softmax(sel_logits, axis=-1)
    _, topk_ids = jax.lax.top_k(sel_logits, top_k)
    topk_w = jnp.take_along_axis(probs, topk_ids, axis=-1)
    topk_w = (topk_w / (jnp.sum(topk_w, axis=-1, keepdims=True) + 1e-8)).astype(x.dtype)

    flat_ids = topk_ids.reshape(-1)
    if valid_mask is not None:
        weights = jnp.broadcast_to(valid_mask[..., None], (B, S, top_k)).reshape(-1).astype(jnp.float32)
        denom = jnp.maximum(jnp.sum(valid_mask.astype(jnp.float32)), 1.0)
        counts = jnp.zeros((num_experts,), dtype=jnp.float32).at[flat_ids].add(weights)
        pass_load = counts / denom
    else:
        counts = jnp.bincount(flat_ids, length=num_experts).astype(jnp.float32)
        pass_load = counts / float(B * S)

    routed_flat = jax_sparse_moe(
        x.reshape(B * S, D),
        p["W1"],
        p["W2"],
        topk_ids.reshape(B * S, top_k),
        topk_w.reshape(B * S, top_k),
        detach_input=detach_input,
        valid_mask=valid_mask.reshape(B * S) if valid_mask is not None else None,
    )
    routed_out = routed_flat.reshape(B, S, D)
    out = shared_out + p["expert_gate"].astype(x.dtype) * routed_out
    return out, jax.lax.stop_gradient(sel_probs), pass_load


def jax_looped_core_block(
    x: jnp.ndarray,
    step_emb: jnp.ndarray,
    p: dict,
    s: dict,
    alpha: jax.Array,
    n_heads: int,
    num_experts: int,
    top_k: int,
    swa_window: int,
    prev_state: jnp.ndarray = None,
    prev_probs: jnp.ndarray = None,
    valid_mask: jnp.ndarray = None,
    detach_moe_input: bool = True,
    swa_rope_cache: tuple = None,
    n_kv_heads: int = None,
    rope_theta: float = 10000.0,
    use_ffn_remat: bool = True,
    fp8_train: bool = False,
    doc_id: jnp.ndarray = None,
    attn_mask: jnp.ndarray = None,
):
    if prev_state is not None and "cross_pass_gate" in p:
        gate_in = jnp.concatenate([x, prev_state], axis=-1)
        g_msg = jax.nn.sigmoid(_linear_q(gate_in, p["cross_pass_gate"]["weight"], fp8_train).astype(jnp.float32)).astype(x.dtype)
        x = x + jnp.asarray(0.25, dtype=x.dtype) * g_msg * prev_state

    x = x + _opt_norm(
        jax_gated_shortconv_layer(rms_norm(x + step_emb, p["n_c1_in"]["weight"]), p["conv1"], fp8_train=fp8_train, doc_id=doc_id),
        p, "n_c1_out",
    )
    if "conv2" in p:
        x = x + _opt_norm(
            jax_gated_shortconv_layer(rms_norm(x, p["n_c2_in"]["weight"]), p["conv2"], fp8_train=fp8_train, doc_id=doc_id),
            p, "n_c2_out",
        )
    x = x + _opt_norm(
        jax_head_wise_gated_attention(
            rms_norm(x, p["n_swa_in"]["weight"]), p["swa"], n_heads,
            window_size=swa_window, rope_cache=swa_rope_cache,
            n_kv_heads=n_kv_heads, rope_theta=rope_theta, fp8_train=fp8_train,
            attn_mask=attn_mask,
        ),
        p, "n_swa_out",
    )
    moe_out, cur_probs, pass_load = jax_hierarchical_moe(
        rms_norm(x, p["n_moe_in"]["weight"]),
        step_emb,
        p["moe"],
        s,
        alpha=alpha,
        num_experts=num_experts,
        top_k=top_k,
        prev_probs=prev_probs,
        valid_mask=valid_mask,
        detach_input=detach_moe_input,
        use_ffn_remat=use_ffn_remat,
        fp8_train=fp8_train,
    )
    x = x + _opt_norm(moe_out, p, "n_moe_out")
    return x, cur_probs, pass_load


# =========================================================
# 3. Parametre Başlatma (PyTorch düzeni ile birebir)
# =========================================================
def _init_linear(key, out_f: int, in_f: int, dtype) -> dict:
    bound = 1.0 / math.sqrt(in_f)
    w = jax.random.uniform(key, (out_f, in_f), dtype=jnp.float32, minval=-bound, maxval=bound).astype(dtype)
    return {"weight": w}


def _init_ffn(key, d_model: int, d_hidden: int, dtype, foldable: bool = True) -> dict:
    if not foldable:
        k1, k2 = jax.random.split(key, 2)
        return {
            "w1": _init_linear(k1, d_hidden, d_model, dtype),
            "w_down_folded": _init_linear(k2, d_model, d_hidden, dtype),
        }
    k1, k2, k3 = jax.random.split(key, 3)
    return {
        "w1": _init_linear(k1, d_hidden, d_model, dtype),
        "w2": _init_linear(k2, d_hidden, d_hidden, dtype),
        "w3": _init_linear(k3, d_model, d_hidden, dtype),
    }


def _init_attn(key, d_model: int, n_heads: int, dtype, n_kv_heads: int = None, use_qk_norm: bool = False) -> dict:
    k1, k2, k3 = jax.random.split(key, 3)
    head_dim = d_model // n_heads
    n_kv = n_heads if n_kv_heads is None else int(n_kv_heads)
    out_qkv = d_model + 2 * n_kv * head_dim
    d = {
        "qkv": _init_linear(k1, out_qkv, d_model, dtype),
        "head_gate": _init_linear(k2, n_heads, d_model, dtype),
        "proj": _init_linear(k3, d_model, d_model, dtype),
    }
    if use_qk_norm:
        d["q_norm"] = {"weight": jnp.ones((head_dim,), dtype=dtype)}
        d["k_norm"] = {"weight": jnp.ones((head_dim,), dtype=dtype)}
    return d


def _init_shortconv(key, d_model: int, kernel_size: int, dtype) -> dict:
    k1, k2, k3 = jax.random.split(key, 3)
    cw = (jax.random.normal(k2, (d_model, kernel_size), dtype=jnp.float32) / math.sqrt(kernel_size)).astype(dtype)
    return {
        "in_proj": _init_linear(k1, d_model * 2, d_model, dtype),
        "conv_w": cw,
        "out_proj": _init_linear(k3, d_model, d_model, dtype),
    }


def _init_local_byte_block(key, d_local: int, n_heads: int, dtype) -> dict:
    ka, kf = jax.random.split(key)
    return {
        "n1": {"weight": jnp.ones((d_local,), dtype=dtype)},
        "attn": _init_attn(ka, d_local, n_heads, dtype),
        "n2": {"weight": jnp.ones((d_local,), dtype=dtype)},
        "ffn": _init_ffn(kf, d_local, d_local * 2, dtype),
    }


def _init_local_conv_block(key, d_model: int, kernel_size: int, dtype, foldable_ffn: bool = False) -> dict:
    kc, kf = jax.random.split(key)
    return {
        "n1": {"weight": jnp.ones((d_model,), dtype=dtype)},
        "conv": _init_shortconv(kc, d_model, kernel_size, dtype),
        "n2": {"weight": jnp.ones((d_model,), dtype=dtype)},
        "ffn": _init_ffn(kf, d_model, d_model * 2, dtype, foldable=foldable_ffn),
    }


def _init_sandwich(
    key,
    d_global: int,
    n_heads: int,
    d_ff: int,
    dtype,
    use_post_norm: bool = True,
    foldable_ffn: bool = True,
    n_kv_heads: int = None,
    use_qk_norm: bool = False,
) -> dict:
    ka, kf = jax.random.split(key)
    blk = {
        "pre_norm1": {"weight": jnp.ones((d_global,), dtype=dtype)},
        "attn": _init_attn(ka, d_global, n_heads, dtype, n_kv_heads=n_kv_heads, use_qk_norm=use_qk_norm),
        "pre_norm2": {"weight": jnp.ones((d_global,), dtype=dtype)},
        "ffn": _init_ffn(kf, d_global, d_ff, dtype, foldable=foldable_ffn),
    }
    if use_post_norm:
        blk["post_norm1"] = {"weight": jnp.ones((d_global,), dtype=dtype)}
        blk["post_norm2"] = {"weight": jnp.ones((d_global,), dtype=dtype)}
    return blk


def _init_core(
    key,
    d_global: int,
    n_heads: int,
    d_expert: int,
    num_experts: int,
    dtype,
    use_second_conv: bool = True,
    use_cross_pass_gate: bool = True,
    use_post_norm: bool = True,
    foldable_ffn: bool = True,
    n_kv_heads: int = None,
    use_qk_norm: bool = False,
) -> dict:
    k = jax.random.split(key, 8)
    w1 = (jax.random.normal(k[3], (num_experts, d_global, d_expert), dtype=jnp.float32) / math.sqrt(d_global)).astype(dtype)
    w2 = (jax.random.normal(k[4], (num_experts, d_expert, d_global), dtype=jnp.float32) / math.sqrt(d_expert)).astype(dtype)
    core = {
        "n_c1_in": {"weight": jnp.ones((d_global,), dtype=dtype)},
        "conv1": _init_shortconv(k[0], d_global, 7, dtype),
        "n_swa_in": {"weight": jnp.ones((d_global,), dtype=dtype)},
        "swa": _init_attn(k[2], d_global, n_heads, dtype, n_kv_heads=n_kv_heads, use_qk_norm=use_qk_norm),
        "n_moe_in": {"weight": jnp.ones((d_global,), dtype=dtype)},
        "moe": {
            "log_scale": jnp.asarray(math.log(4.0), dtype=dtype),
            "W1": w1,
            "W2": w2,
            "expert_gate": jnp.asarray(0.5, dtype=dtype),
            "shared_manager": _init_ffn(k[5], d_global, d_expert, dtype, foldable=foldable_ffn),
            "router": _init_linear(k[6], num_experts, d_global * 2, dtype),
        },
    }
    if use_post_norm:
        core["n_c1_out"] = {"weight": jnp.ones((d_global,), dtype=dtype)}
        core["n_swa_out"] = {"weight": jnp.ones((d_global,), dtype=dtype)}
        core["n_moe_out"] = {"weight": jnp.ones((d_global,), dtype=dtype)}
    if use_second_conv:
        core["n_c2_in"] = {"weight": jnp.ones((d_global,), dtype=dtype)}
        core["conv2"] = _init_shortconv(k[1], d_global, 7, dtype)
        if use_post_norm:
            core["n_c2_out"] = {"weight": jnp.ones((d_global,), dtype=dtype)}
    if use_cross_pass_gate:
        core["cross_pass_gate"] = _init_linear(k[7], d_global, d_global * 2, dtype)
    return core


def init_v1_params(cfg: JaxV1Config, key: jax.Array, dtype=jnp.bfloat16):
    k = jax.random.split(key, 14)
    params = {
        "bos_patch": jnp.zeros((1, 1, cfg.d_global), dtype=dtype),
        "byte_emb": {"weight": jax.random.normal(k[0], (cfg.vocab_size, cfg.d_local), dtype=jnp.float32).astype(dtype)},
        "enc_blocks": {
            "0": _init_local_byte_block(k[1], cfg.d_local, cfg.n_heads, dtype),
            "1": _init_local_byte_block(k[2], cfg.d_local, cfg.n_heads, dtype),
        },
        "patch_in_pos": {"weight": jax.random.normal(k[3], (cfg.patch_size, cfg.d_local), dtype=jnp.float32).astype(dtype)},
        "patch_pool_attn": _init_linear(k[4], 1, cfg.d_local, dtype),
        "enc_to_global": _init_linear(k[5], cfg.d_global, cfg.d_local * 2, dtype),
        "prelude": _init_sandwich(k[6], cfg.d_global, cfg.n_heads, cfg.d_expert, dtype),
        "step_emb": {"weight": jax.random.normal(k[7], (cfg.num_loops, cfg.d_global), dtype=jnp.float32).astype(dtype)},
        "core": _init_core(k[8], cfg.d_global, cfg.n_heads, cfg.d_expert, cfg.num_experts, dtype),
        "postlude": _init_sandwich(k[9], cfg.d_global, cfg.n_heads, cfg.d_expert, dtype),
        "global_out_norm": {"weight": jnp.ones((cfg.d_global,), dtype=dtype)},
        "global_to_local": _init_linear(k[10], cfg.d_local, cfg.d_global, dtype),
        "dec_in_patch_pos": {"weight": jax.random.normal(k[11], (cfg.patch_size, cfg.d_local), dtype=jnp.float32).astype(dtype)},
        "dec_blocks": {
            "0": _init_local_byte_block(k[12], cfg.d_local, cfg.n_heads, dtype),
            "1": _init_local_byte_block(k[13], cfg.d_local, cfg.n_heads, dtype),
        },
        "out_norm": {"weight": jnp.ones((cfg.d_local,), dtype=dtype)},
        "lm_head": _init_linear(jax.random.fold_in(key, 100), cfg.vocab_size, cfg.d_local, dtype),
        "mtp_projs": {
            str(i): {"0": _init_linear(jax.random.fold_in(key, 200 + i), cfg.d_local, cfg.d_local, dtype)}
            for i in range(max(0, cfg.mtp_depth - 1))
        },
    }
    state = {
        "core": {
            "moe": {
                "expert_bias": jnp.zeros((cfg.num_experts,), dtype=jnp.float32),
                "last_expert_load": jnp.full((cfg.num_experts,), cfg.top_k / float(cfg.num_experts), dtype=jnp.float32),
            }
        }
    }
    return params, state


def init_v2_params(cfg: JaxV2Config, key: jax.Array, dtype=jnp.bfloat16):
    k = jax.random.split(key, 6)
    num_stages = len(cfg.target_ratios)

    def _build_stage(stage_idx: int, s_key: jax.Array):
        sk = jax.random.split(s_key, 8)
        d_in = cfg.d_local if stage_idx == 0 else cfg.d_global
        d_inner = cfg.d_global
        enc_blocks = {
            str(i): _init_local_conv_block(jax.random.fold_in(sk[0], i), d_in, 7, dtype, foldable_ffn=cfg.use_foldable_ffn)
            for i in range(cfg.local_layers)
        }
        dec_blocks = {
            str(i): _init_local_conv_block(jax.random.fold_in(sk[1], i), d_in, 7, dtype, foldable_ffn=cfg.use_foldable_ffn)
            for i in range(cfg.local_layers)
        }
        if stage_idx + 1 < num_stages:
            inner = _build_stage(stage_idx + 1, sk[2])
        else:
            bk = jax.random.split(sk[2], 4)
            n_pre = max(1, cfg.num_global_layers // 2)
            n_post = max(1, cfg.num_global_layers - n_pre)
            inner = {
                "prelude": _init_sandwich(
                    bk[0], cfg.d_global, cfg.n_heads, cfg.d_expert, dtype,
                    use_post_norm=cfg.use_post_norm, foldable_ffn=cfg.use_foldable_ffn,
                    n_kv_heads=cfg.n_kv_heads, use_qk_norm=cfg.use_qk_norm,
                ),
                "step_emb": {"weight": jax.random.normal(bk[1], (cfg.num_loops, cfg.d_global), dtype=jnp.float32).astype(dtype)},
                "core": _init_core(
                    bk[2], cfg.d_global, cfg.n_heads, cfg.d_expert, cfg.num_experts, dtype,
                    use_second_conv=cfg.use_second_conv, use_cross_pass_gate=cfg.use_cross_pass_gate,
                    use_post_norm=cfg.use_post_norm, foldable_ffn=cfg.use_foldable_ffn,
                    n_kv_heads=cfg.n_kv_heads, use_qk_norm=cfg.use_qk_norm,
                ),
                "postlude": _init_sandwich(
                    bk[3], cfg.d_global, cfg.n_heads, cfg.d_expert, dtype,
                    use_post_norm=cfg.use_post_norm, foldable_ffn=cfg.use_foldable_ffn,
                    n_kv_heads=cfg.n_kv_heads, use_qk_norm=cfg.use_qk_norm,
                ),
                "global_out_norm": {"weight": jnp.ones((cfg.d_global,), dtype=dtype)},
            }
            if n_pre > 1:
                inner["extra_preludes"] = {
                    str(i): _init_sandwich(
                        jax.random.fold_in(bk[0], 100 + i), cfg.d_global, cfg.n_heads, cfg.d_expert, dtype,
                        use_post_norm=cfg.use_post_norm, foldable_ffn=cfg.use_foldable_ffn,
                        n_kv_heads=cfg.n_kv_heads, use_qk_norm=cfg.use_qk_norm,
                    )
                    for i in range(n_pre - 1)
                }
            if cfg.num_core_layers > 1:
                inner["extra_cores"] = {
                    str(i): _init_core(
                        jax.random.fold_in(bk[2], 100 + i), cfg.d_global, cfg.n_heads, cfg.d_expert, cfg.num_experts, dtype,
                        use_second_conv=cfg.use_second_conv, use_cross_pass_gate=cfg.use_cross_pass_gate,
                        use_post_norm=cfg.use_post_norm, foldable_ffn=cfg.use_foldable_ffn,
                        n_kv_heads=cfg.n_kv_heads, use_qk_norm=cfg.use_qk_norm,
                    )
                    for i in range(cfg.num_core_layers - 1)
                }
            if n_post > 1:
                inner["extra_postludes"] = {
                    str(i): _init_sandwich(
                        jax.random.fold_in(bk[3], 100 + i), cfg.d_global, cfg.n_heads, cfg.d_expert, dtype,
                        use_post_norm=cfg.use_post_norm, foldable_ffn=cfg.use_foldable_ffn,
                        n_kv_heads=cfg.n_kv_heads, use_qk_norm=cfg.use_qk_norm,
                    )
                    for i in range(n_post - 1)
                }
        return {
            "enc_blocks": enc_blocks,
            "chunk_router": {
                "w_q": {"weight": jnp.eye(d_in, dtype=dtype)},
                "w_k": {"weight": jnp.array(jnp.eye(d_in, dtype=dtype), copy=True)},
            },
            "enc_to_inner": _init_linear(sk[3], d_inner, d_in, dtype),
            "inner": inner,
            "inner_to_dec": _init_linear(sk[4], d_in, d_inner, dtype),
            "enc_res": _init_linear(sk[5], d_in, d_in, dtype),
            "dec_blocks": dec_blocks,
        }

    params = {
        "byte_emb": {"weight": jax.random.normal(k[0], (cfg.vocab_size, cfg.d_local), dtype=jnp.float32).astype(dtype)},
        "stage": _build_stage(0, k[1]),
        "out_norm": {"weight": jnp.ones((cfg.d_local,), dtype=dtype)},
        "lm_head": _init_linear(k[2], cfg.vocab_size, cfg.d_local, dtype),
        "mtp_projs": {
            str(i): {"0": _init_linear(jax.random.fold_in(k[3], i), cfg.d_local, cfg.d_local, dtype)}
            for i in range(max(0, cfg.mtp_depth - 1))
        },
    }
    if cfg.chunk_mtp_weight > 0.0 and cfg.chunk_mtp_horizons > 0 and cfg.chunk_mtp_bytes > 0:
        params["chunk_mtp_norm"] = {"weight": jnp.ones((cfg.d_global,), dtype=dtype)}
        params["chunk_mtp_projs"] = {
            str(i): {"0": _init_linear(jax.random.fold_in(k[4], i), cfg.d_global, cfg.d_global, dtype)}
            for i in range(cfg.chunk_mtp_horizons)
        }
        params["chunk_mtp_head"] = _init_linear(k[5], cfg.chunk_mtp_bytes * cfg.vocab_size, cfg.d_global, dtype)
    def _init_moe_s():
        return {
            "expert_bias": jnp.zeros((cfg.num_experts,), dtype=jnp.float32),
            "last_expert_load": jnp.full((cfg.num_experts,), cfg.top_k / float(cfg.num_experts), dtype=jnp.float32),
        }

    backbone_state = {"core": {"moe": _init_moe_s()}}
    if cfg.num_core_layers > 1:
        backbone_state["extra_cores"] = {
            str(i): {"moe": _init_moe_s()} for i in range(cfg.num_core_layers - 1)
        }
    state = {"backbone": backbone_state}
    return params, state


# =========================================================
# 4. Model İleri Geçişi (v1.1 & v2 H-Net + Kayıp Fonksiyonu)
# =========================================================
def _cross_entropy_loss(logits: jnp.ndarray, targets: jnp.ndarray, ignore_index: int = -100) -> jnp.ndarray:
    logits_f = logits.astype(jnp.float32)
    log_probs = jax.nn.log_softmax(logits_f, axis=-1)
    valid = targets != ignore_index
    safe_t = jnp.where(valid, targets, 0)
    nll = -jnp.take_along_axis(log_probs, safe_t[..., None], axis=-1)[..., 0]
    vm = valid.astype(jnp.float32)
    return jnp.sum(nll * vm) / jnp.maximum(jnp.sum(vm), 1.0)


def chunked_linear_ce_jax(
    h: jnp.ndarray,
    weight: jnp.ndarray,
    targets: jnp.ndarray,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    k_per_row: int = 1,
) -> jnp.ndarray:
    """
    HBM/VRAM-dostu Chunked Linear + Cross-Entropy (jax.lax.scan + jax.checkpoint).
    Tam (B, L, V) FP32 logit tensörünü HBM'de açmadan main_loss, Byte-MTP ve Chunk-MTP hesaplar.
    """
    D = h.shape[-1]
    h_flat = h.reshape(-1, D)
    N = h_flat.shape[0]
    V = weight.shape[0] // k_per_row
    t_flat = targets.reshape(N, k_per_row)

    @jax.checkpoint
    def _chunk_nll(h_c, t_c):
        # h_c: (C, D), t_c: (C, k_per_row)
        logits_c = _linear(h_c, weight).astype(jnp.float32).reshape(-1, k_per_row, V)
        valid = t_c != ignore_index
        safe_t = jnp.where(valid, t_c, 0)
        log_p = jax.nn.log_softmax(logits_c, axis=-1)
        nll = -jnp.take_along_axis(log_p, safe_t[..., None], axis=-1)[..., 0]
        vm = valid.astype(jnp.float32)
        return jnp.sum(nll * vm), jnp.sum(vm)

    if N <= chunk_size:
        nll_sum, cnt_sum = _chunk_nll(h_flat, t_flat)
        return nll_sum / jnp.maximum(cnt_sum, 1.0)

    n_chunks = (N + chunk_size - 1) // chunk_size
    pad = n_chunks * chunk_size - N
    if pad > 0:
        h_pad = jnp.concatenate([h_flat, jnp.zeros((pad, D), dtype=h_flat.dtype)], axis=0)
        t_pad = jnp.concatenate([t_flat, jnp.full((pad, k_per_row), ignore_index, dtype=t_flat.dtype)], axis=0)
    else:
        h_pad = h_flat
        t_pad = t_flat

    h_chunks = h_pad.reshape(n_chunks, chunk_size, D)
    t_chunks = t_pad.reshape(n_chunks, chunk_size, k_per_row)

    def _scan_body(carry, xs):
        acc_nll, acc_cnt = carry
        h_c, t_c = xs
        nll_c, cnt_c = _chunk_nll(h_c, t_c)
        return (acc_nll + nll_c, acc_cnt + cnt_c), None

    (total_nll, total_cnt), _ = jax.lax.scan(
        _scan_body,
        (jnp.asarray(0.0, dtype=jnp.float32), jnp.asarray(0.0, dtype=jnp.float32)),
        (h_chunks, t_chunks),
    )
    return total_nll / jnp.maximum(total_cnt, 1.0)


def make_fsdp_sharding_mask(params: dict, dp_n: int) -> dict:
    """FSDP/ZeRO-3 icin her parametre yapraginin axis-0 sharded (True) veya replicated (False) bilgisini uretir."""
    n = max(1, int(dp_n))
    return jax.tree_util.tree_map(
        lambda a: bool(n > 1 and a.ndim >= 2 and (a.shape[0] % n == 0)),
        params,
    )


def _fsdp_gather_leaf(arr: jnp.ndarray, is_sharded: bool, fsdp_axis: str = None) -> jnp.ndarray:
    if fsdp_axis is None or not is_sharded:
        return arr
    return jax.lax.all_gather(arr, fsdp_axis, axis=0, tiled=True)


def _fsdp_gather_tree(tree, mask, fsdp_axis: str = None):
    if fsdp_axis is None or mask is None:
        return tree
    return jax.tree_util.tree_map(
        lambda a, m: jax.lax.all_gather(a, fsdp_axis, axis=0, tiled=True) if m else a,
        tree,
        mask,
    )


def _compute_losses_and_mtp(
    dec_norm,
    logits,
    params,
    targets,
    base_extra_loss,
    use_mtp: bool,
    fp8_train: bool = False,
    fsdp_axis: str = None,
    fsdp_mask: dict = None,
    doc_id: jnp.ndarray = None,
    tgt_doc_id: jnp.ndarray = None,
):
    lm_w = _fsdp_gather_leaf(
        params["lm_head"]["weight"],
        fsdp_mask["lm_head"]["weight"] if fsdp_mask is not None else False,
        fsdp_axis,
    )
    main_targets = jnp.where(tgt_doc_id == doc_id, targets, -100) if (doc_id is not None and tgt_doc_id is not None) else targets
    if logits is not None:
        main_loss = _cross_entropy_loss(logits, main_targets)
    else:
        main_loss = chunked_linear_ce_jax(dec_norm, lm_w, main_targets, chunk_size=1024)
    loss = main_loss + base_extra_loss
    n_mtp = len(params["mtp_projs"])
    if use_mtp and n_mtp > 0:
        mtp_h = dec_norm
        for k_idx in range(n_mtp):
            shift = k_idx + 1
            ks = str(k_idx)
            proj_w = _fsdp_gather_leaf(
                params["mtp_projs"][ks]["0"]["weight"],
                fsdp_mask["mtp_projs"][ks]["0"]["weight"] if fsdp_mask is not None else False,
                fsdp_axis,
            )
            mtp_h = mtp_h + jax.nn.silu(_linear_q(mtp_h, proj_w, fp8_train))
            t_shift = targets[:, shift:]
            if doc_id is not None and tgt_doc_id is not None:
                t_shift = jnp.where(tgt_doc_id[:, shift:] == doc_id[:, :-shift], t_shift, -100)
            mtp_l = chunked_linear_ce_jax(mtp_h[:, :-shift, :], lm_w, t_shift, chunk_size=1024)
            loss = loss + (0.25 / float(n_mtp)) * mtp_l
    return loss, main_loss


def _apply_global_backbone(
    z: jnp.ndarray,
    bp: dict,
    backbone_or_moe_state: dict,
    alpha: jax.Array,
    n_heads: int,
    num_experts: int,
    top_k: int,
    num_loops: int,
    swa_window: int,
    valid_mask: jnp.ndarray = None,
    return_loop_probs: bool = False,
    detach_moe_input: bool = True,
    n_kv_heads: int = None,
    rope_theta: float = 10000.0,
    grad_checkpoint: bool = False,
    fp8_train: bool = False,
    fsdp_axis: str = None,
    fsdp_mask: dict = None,
    doc_id: jnp.ndarray = None,
):
    d_global = bp["global_out_norm"]["weight"].shape[0]
    g_rope = build_rope_cache(z.shape[1], d_global // n_heads, base=rope_theta)

    global_mask = None
    swa_mask = None
    if doc_id is not None:
        S = z.shape[1]
        pos = jnp.arange(S, dtype=jnp.int32)
        causal = pos[:, None] >= pos[None, :]
        same_doc = doc_id[:, :, None] == doc_id[:, None, :]
        global_mask = (causal[None, :, :] & same_doc)[:, None, :, :]
        if swa_window is not None and swa_window < S:
            swa_win = (pos[:, None] - pos[None, :]) < swa_window
            swa_mask = (causal[None, :, :] & swa_win[None, :, :] & same_doc)[:, None, :, :]
        else:
            swa_mask = global_mask

    preludes = [bp["prelude"]]
    if "extra_preludes" in bp:
        preludes.extend(bp["extra_preludes"][str(i)] for i in range(len(bp["extra_preludes"])))
    cores_p = [bp["core"]]
    if "extra_cores" in bp:
        cores_p.extend(bp["extra_cores"][str(i)] for i in range(len(bp["extra_cores"])))
    postludes = [bp["postlude"]]
    if "extra_postludes" in bp:
        postludes.extend(bp["extra_postludes"][str(i)] for i in range(len(bp["extra_postludes"])))

    if "core" in backbone_or_moe_state:
        cores_s = [backbone_or_moe_state["core"]["moe"]]
        if "extra_cores" in backbone_or_moe_state:
            cores_s.extend(backbone_or_moe_state["extra_cores"][str(i)]["moe"] for i in range(len(cores_p) - 1))
    else:
        cores_s = [backbone_or_moe_state]

    use_ffn_remat = not grad_checkpoint
    pre_m = fsdp_mask["prelude"] if (fsdp_axis is not None and fsdp_mask is not None) else None
    core_m = fsdp_mask["core"] if (fsdp_axis is not None and fsdp_mask is not None) else None
    post_m = fsdp_mask["postlude"] if (fsdp_axis is not None and fsdp_mask is not None) else None

    def _pre_fn(x_, p_, a_, rc_, gm_):
        p_full = _fsdp_gather_tree(p_, pre_m, fsdp_axis)
        return jax_global_sandwich_block(
            x_, p_full, n_heads, a_, rope_cache=rc_, n_kv_heads=n_kv_heads, rope_theta=rope_theta,
            use_ffn_remat=use_ffn_remat, fp8_train=fp8_train, attn_mask=gm_,
        )

    def _post_fn(x_, p_, a_, rc_, gm_):
        p_full = _fsdp_gather_tree(p_, post_m, fsdp_axis)
        return jax_global_sandwich_block(
            x_, p_full, n_heads, a_, rope_cache=rc_, n_kv_heads=n_kv_heads, rope_theta=rope_theta,
            use_ffn_remat=use_ffn_remat, fp8_train=fp8_train, attn_mask=gm_,
        )

    def _core_fn(x_, se_, p_, s_, a_, ps_, pp_, vm_, rc_, did_, sm_):
        p_full = _fsdp_gather_tree(p_, core_m, fsdp_axis)
        return jax_looped_core_block(
            x_, se_, p_full, s_, a_, n_heads, num_experts, top_k, swa_window,
            prev_state=ps_, prev_probs=pp_, valid_mask=vm_,
            detach_moe_input=detach_moe_input, swa_rope_cache=rc_,
            n_kv_heads=n_kv_heads, rope_theta=rope_theta, use_ffn_remat=use_ffn_remat,
            fp8_train=fp8_train, doc_id=did_, attn_mask=sm_,
        )

    if grad_checkpoint:
        _pre_fn = jax.checkpoint(_pre_fn)
        _post_fn = jax.checkpoint(_post_fn)
        _core_fn = jax.checkpoint(_core_fn)

    g = z
    for p_blk in preludes:
        g = _pre_fn(g, p_blk, alpha, g_rope, global_mask)

    n_cores = len(cores_p)
    prev_states = [None] * n_cores
    prev_probs_list = [None] * n_cores
    per_core_loads = [[] for _ in range(n_cores)]
    loop_probs = []
    step_emb_w = _fsdp_gather_leaf(
        bp["step_emb"]["weight"],
        fsdp_mask["step_emb"]["weight"] if (fsdp_axis is not None and fsdp_mask is not None) else False,
        fsdp_axis,
    )
    for t in range(num_loops):
        s_emb = step_emb_w[t][None, None, :]
        for c_idx in range(n_cores):
            g_in = g
            g, cur_probs, pass_load = _core_fn(
                g, s_emb, cores_p[c_idx], cores_s[c_idx], alpha,
                prev_states[c_idx], prev_probs_list[c_idx], valid_mask, g_rope, doc_id, swa_mask,
            )
            prev_states[c_idx] = g_in
            prev_probs_list[c_idx] = cur_probs
            per_core_loads[c_idx].append(pass_load)
            if return_loop_probs and c_idx == 0:
                if valid_mask is not None:
                    vm = valid_mask.astype(jnp.float32)[..., None]
                    loop_probs.append(jnp.sum(cur_probs * vm, axis=(0, 1)) / jnp.maximum(jnp.sum(vm), 1.0))
                else:
                    loop_probs.append(jnp.mean(cur_probs, axis=(0, 1)))

    for p_blk in postludes:
        g = _post_fn(g, p_blk, alpha, g_rope, global_mask)
    g = rms_norm(g, bp["global_out_norm"]["weight"])
    avg_loads = jnp.stack([jnp.mean(jnp.stack(ls, axis=0), axis=0) for ls in per_core_loads], axis=0)
    return g, avg_loads, loop_probs


def apply_v1(
    params: dict,
    state: dict,
    cfg: JaxV1Config,
    idx: jnp.ndarray,
    targets: jnp.ndarray = None,
    alpha: jax.Array = 1.0,
    use_mtp: bool = True,
    return_loop_probs: bool = False,
    fp8_train: bool = False,
    fsdp_axis: str = None,
    fsdp_mask: dict = None,
):
    B, S = idx.shape
    P = S // cfg.patch_size
    alpha_arr = jnp.asarray(alpha, dtype=jnp.float32)
    fm = fsdp_mask if fsdp_axis is not None else None

    loc_rope = build_rope_cache(S, cfg.d_local // cfg.n_heads)
    emb_w = _fsdp_gather_leaf(params["byte_emb"]["weight"], fm["byte_emb"]["weight"] if fm else False, fsdp_axis)
    h = emb_w[idx]
    for i in range(len(params["enc_blocks"])):
        ks = str(i)
        blk_p = _fsdp_gather_tree(params["enc_blocks"][ks], fm["enc_blocks"][ks] if fm else None, fsdp_axis)
        h = jax_local_byte_block(
            h, blk_p, cfg.n_heads, swa_window=64, alpha=alpha_arr, rope_cache=loc_rope,
            fp8_train=fp8_train,
        )

    h_p = h.reshape(B, P, cfg.patch_size, cfg.d_local)
    pip_w = _fsdp_gather_leaf(params["patch_in_pos"]["weight"], fm["patch_in_pos"]["weight"] if fm else False, fsdp_axis)
    h_p_pos = h_p + pip_w.reshape(1, 1, cfg.patch_size, cfg.d_local)
    ppa_w = _fsdp_gather_leaf(params["patch_pool_attn"]["weight"], fm["patch_pool_attn"]["weight"] if fm else False, fsdp_axis)
    w = jax.nn.softmax(_linear(h_p_pos, ppa_w).astype(jnp.float32), axis=2).astype(h.dtype)
    pooled = jnp.sum(h_p_pos * w, axis=2)
    last_b = h_p[:, :, -1, :]
    e2g_w = _fsdp_gather_leaf(params["enc_to_global"]["weight"], fm["enc_to_global"]["weight"] if fm else False, fsdp_axis)
    g = _linear_q(jnp.concatenate([pooled, last_b], axis=-1), e2g_w, fp8_train)

    moe_state = state["core"]["moe"]
    g, avg_loads, loop_probs = _apply_global_backbone(
        g, params, moe_state,
        alpha=alpha_arr, n_heads=cfg.n_heads, num_experts=cfg.num_experts,
        top_k=cfg.top_k, num_loops=cfg.num_loops, swa_window=min(32, P),
        valid_mask=None, return_loop_probs=return_loop_probs, fp8_train=fp8_train,
        fsdp_axis=fsdp_axis, fsdp_mask=fm,
    )
    avg_load = avg_loads[0]

    bos = jnp.broadcast_to(params["bos_patch"], (B, 1, cfg.d_global))
    shifted_g = jnp.concatenate([bos, g[:, :-1, :]], axis=1)
    g2l_w = _fsdp_gather_leaf(params["global_to_local"]["weight"], fm["global_to_local"]["weight"] if fm else False, fsdp_axis)
    g_loc = _linear_q(shifted_g, g2l_w, fp8_train)
    dipp_w = _fsdp_gather_leaf(params["dec_in_patch_pos"]["weight"], fm["dec_in_patch_pos"]["weight"] if fm else False, fsdp_axis)
    g_exp = (g_loc[:, :, None, :] + dipp_w.reshape(1, 1, cfg.patch_size, cfg.d_local)).reshape(
        B, S, cfg.d_local
    )

    dec_h = h + g_exp
    for i in range(len(params["dec_blocks"])):
        ks = str(i)
        blk_p = _fsdp_gather_tree(params["dec_blocks"][ks], fm["dec_blocks"][ks] if fm else None, fsdp_axis)
        dec_h = jax_local_byte_block(
            dec_h, blk_p, cfg.n_heads, swa_window=64, alpha=alpha_arr, rope_cache=loc_rope,
            fp8_train=fp8_train,
        )
    dec_norm = rms_norm(dec_h, params["out_norm"]["weight"])
    lm_w = _fsdp_gather_leaf(params["lm_head"]["weight"], fm["lm_head"]["weight"] if fm else False, fsdp_axis)
    logits = _linear(dec_norm, lm_w)

    loss = None
    main_loss = None
    if targets is not None:
        loss, main_loss = _compute_losses_and_mtp(
            dec_norm, logits, params, targets, jnp.asarray(0.0, dtype=jnp.float32), use_mtp, fp8_train=fp8_train,
            fsdp_axis=fsdp_axis, fsdp_mask=fm,
        )

    aux = {
        "avg_expert_load": jax.lax.stop_gradient(avg_load),
        "loop_probs": loop_probs,
        "stage_stats": (),
    }
    return logits, loss, main_loss, aux


def _apply_hnet_stage(
    x: jnp.ndarray,
    sp: dict,
    backbone_state: dict,
    cfg: JaxV2Config,
    stage_idx: int,
    max_in_len: int,
    alpha: jax.Array,
    valid_mask: jnp.ndarray = None,
    return_loop_probs: bool = False,
    return_chunk_info: bool = False,
    fp8_train: bool = False,
    fsdp_axis: str = None,
    fsdp_mask: dict = None,
    doc_id: jnp.ndarray = None,
):
    B, L, _ = x.shape
    num_stages = len(cfg.target_ratios)
    target_ratio = cfg.target_ratios[stage_idx]
    m_cap = compute_m_cap(max_in_len, target_ratio, cap_factor=cfg.cap_factor, align=64)
    local_blk_ckpt = _jax_local_conv_block_ckpt_fp8 if fp8_train else _jax_local_conv_block_ckpt
    sm = fsdp_mask if fsdp_axis is not None else None

    h = x
    for i in range(len(sp["enc_blocks"])):
        ks = str(i)
        blk_p = sp["enc_blocks"][ks]
        if sm is not None:
            blk_m = sm["enc_blocks"][ks]
            if cfg.grad_checkpoint:
                h = jax.checkpoint(
                    lambda x_, bp_, a_, d_, _bm=blk_m: jax_local_conv_block(
                        x_, _fsdp_gather_tree(bp_, _bm, fsdp_axis), a_, use_ffn_remat=False, fp8_train=fp8_train, doc_id=d_
                    )
                )(h, blk_p, alpha, doc_id)
            else:
                h = jax_local_conv_block(h, _fsdp_gather_tree(blk_p, blk_m, fsdp_axis), alpha, fp8_train=fp8_train, doc_id=doc_id)
        else:
            h = local_blk_ckpt(h, blk_p, alpha, doc_id) if cfg.grad_checkpoint else jax_local_conv_block(h, blk_p, alpha, fp8_train=fp8_train, doc_id=doc_id)

    # ChunkRouter (FP32 kosinüs sınır tahmini + EOS doküman başı p=1.0 zorunlu flush)
    cr_p = _fsdp_gather_tree(sp["chunk_router"], sm["chunk_router"] if sm is not None else None, fsdp_axis)
    wq = cr_p["w_q"]["weight"].astype(jnp.float32)
    wk = cr_p["w_k"]["weight"].astype(jnp.float32)
    hf = h.astype(jnp.float32)
    q = _linear(hf, wq)
    k = _linear(hf, wk)
    q = q * jax.lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-12)
    k = k * jax.lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-12)
    p0 = jnp.ones((B, 1), dtype=jnp.float32)
    if L > 1:
        cos_sim = jnp.sum(q[:, 1:, :] * k[:, :-1, :], axis=-1)
        p_tail = 0.5 * (1.0 - cos_sim)
        p = jnp.clip(jnp.concatenate([p0, p_tail], axis=1), 0.0, 1.0)
    else:
        p = p0
    b = p >= 0.5
    if doc_id is not None:
        if L > 1:
            doc_start = jnp.concatenate([jnp.ones((B, 1), dtype=jnp.bool_), doc_id[:, 1:] != doc_id[:, :-1]], axis=1)
        else:
            doc_start = jnp.ones((B, 1), dtype=jnp.bool_)
        if valid_mask is not None:
            doc_start = doc_start & valid_mask
        p = jnp.where(doc_start, jnp.ones_like(p), p)
        b = b | doc_start
    if valid_mask is not None:
        b = b & valid_mask

    # Zero-Sync sağ-pad'li bounded paketleme (cur_cap <= m_cap sabit garantili)
    cur_cap = m_cap if (L == max_in_len or L > m_cap) else L
    chunk_idx_raw = jnp.cumsum(b.astype(jnp.int32), axis=1) - 1
    valid_b = b & (chunk_idx_raw < cur_cap)
    m_t = jnp.cumsum(valid_b.astype(jnp.int32), axis=1) - 1
    M_b = jnp.sum(valid_b.astype(jnp.int32), axis=1)

    dst = jnp.where(valid_b, m_t, cur_cap)
    b_idx = jnp.arange(B, dtype=jnp.int32)[:, None]

    # bias=False gereği scatter sonrası enc_to_inner ve gather öncesi inner_to_dec özdeştir
    d_in = h.shape[-1]
    h_packed = jnp.zeros((B, cur_cap + 1, d_in), dtype=h.dtype).at[b_idx, dst].set(h)[:, :cur_cap, :]
    e2i_w = _fsdp_gather_leaf(sp["enc_to_inner"]["weight"], sm["enc_to_inner"]["weight"] if sm is not None else False, fsdp_axis)
    z_packed = _linear_q(h_packed, e2i_w, fp8_train)
    p_packed = jnp.ones((B, cur_cap + 1), dtype=jnp.float32).at[b_idx, dst].set(p)[:, :cur_cap]
    inner_valid_mask = jnp.arange(cur_cap, dtype=jnp.int32)[None, :] < M_b[:, None]
    if doc_id is not None:
        inner_doc_id = jnp.zeros((B, cur_cap + 1), dtype=jnp.int32).at[b_idx, dst].set(doc_id.astype(jnp.int32))[:, :cur_cap]
    else:
        inner_doc_id = None

    inner_m = sm["inner"] if sm is not None else None
    if stage_idx + 1 < num_stages:
        o_inner, inner_ratio_loss, avg_loads, loop_probs, inner_stats = _apply_hnet_stage(
            z_packed, sp["inner"], backbone_state, cfg,
            stage_idx=stage_idx + 1, max_in_len=m_cap, alpha=alpha,
            valid_mask=inner_valid_mask, return_loop_probs=return_loop_probs,
            fp8_train=fp8_train, fsdp_axis=fsdp_axis, fsdp_mask=inner_m, doc_id=inner_doc_id,
        )
    else:
        o_inner, avg_loads, loop_probs = _apply_global_backbone(
            z_packed, sp["inner"], backbone_state,
            alpha=alpha, n_heads=cfg.n_heads, num_experts=cfg.num_experts,
            top_k=cfg.top_k, num_loops=cfg.num_loops, swa_window=min(int(cfg.swa_window), m_cap),
            valid_mask=inner_valid_mask, return_loop_probs=return_loop_probs,
            detach_moe_input=cfg.detach_moe_input, n_kv_heads=cfg.n_kv_heads,
            rope_theta=cfg.rope_theta, grad_checkpoint=cfg.grad_checkpoint,
            fp8_train=fp8_train, fsdp_axis=fsdp_axis, fsdp_mask=inner_m, doc_id=inner_doc_id,
        )
        inner_ratio_loss = jnp.asarray(0.0, dtype=jnp.float32)
        inner_stats = ()

    o_smooth = jax_causal_ema_scan(o_inner, p_packed)
    i2d_w = _fsdp_gather_leaf(sp["inner_to_dec"]["weight"], sm["inner_to_dec"]["weight"] if sm is not None else False, fsdp_axis)
    o_dec_chunks = _linear_q(o_smooth, i2d_w, fp8_train)
    o_up_dec = jnp.take_along_axis(o_dec_chunks, m_t[..., None], axis=1)

    c_t = jnp.where(valid_b, p, 1.0 - p)
    ste_c = (c_t + jax.lax.stop_gradient(1.0 - c_t)).astype(h.dtype)[..., None]
    er_w = _fsdp_gather_leaf(sp["enc_res"]["weight"], sm["enc_res"]["weight"] if sm is not None else False, fsdp_axis)
    dec_in = _linear_q(h, er_w, fp8_train) + ste_c * o_up_dec

    dec_h = dec_in
    for i in range(len(sp["dec_blocks"])):
        ks = str(i)
        blk_p = sp["dec_blocks"][ks]
        if sm is not None:
            blk_m = sm["dec_blocks"][ks]
            if cfg.grad_checkpoint:
                dec_h = jax.checkpoint(
                    lambda x_, bp_, a_, d_, _bm=blk_m: jax_local_conv_block(
                        x_, _fsdp_gather_tree(bp_, _bm, fsdp_axis), a_, use_ffn_remat=False, fp8_train=fp8_train, doc_id=d_
                    )
                )(dec_h, blk_p, alpha, doc_id)
            else:
                dec_h = jax_local_conv_block(dec_h, _fsdp_gather_tree(blk_p, blk_m, fsdp_axis), alpha, fp8_train=fp8_train, doc_id=doc_id)
        else:
            dec_h = local_blk_ckpt(dec_h, blk_p, alpha, doc_id) if cfg.grad_checkpoint else jax_local_conv_block(dec_h, blk_p, alpha, fp8_train=fp8_train, doc_id=doc_id)

    N = target_ratio
    if valid_mask is not None:
        vm_f = valid_mask.astype(jnp.float32)
        denom = jnp.maximum(jnp.sum(vm_f), 1.0)
        F_rate = jnp.sum(b.astype(jnp.float32) * vm_f) / denom
        G_rate = jnp.sum(p * vm_f) / denom
        dropped = (b & (~valid_b)).astype(jnp.float32) * vm_f
        b_sum = jnp.maximum(jnp.sum(b.astype(jnp.float32) * vm_f), 1.0)
    else:
        F_rate = jnp.mean(b.astype(jnp.float32))
        G_rate = jnp.mean(p)
        dropped = (b & (~valid_b)).astype(jnp.float32)
        b_sum = jnp.maximum(jnp.sum(b.astype(jnp.float32)), 1.0)

    stage_ratio_loss = (N / (N - 1.0)) * ((N - 1.0) * F_rate * G_rate + (1.0 - F_rate) * (1.0 - G_rate))
    ovf_rate = jnp.sum(dropped) / b_sum
    stat = (jax.lax.stop_gradient(F_rate), jax.lax.stop_gradient(ovf_rate), jax.lax.stop_gradient(stage_ratio_loss))
    if return_chunk_info:
        return dec_h, stage_ratio_loss + inner_ratio_loss, avg_loads, loop_probs, (stat,) + inner_stats, (o_inner, dst, cur_cap)
    return dec_h, stage_ratio_loss + inner_ratio_loss, avg_loads, loop_probs, (stat,) + inner_stats


def apply_v2(
    params: dict,
    state: dict,
    cfg: JaxV2Config,
    idx: jnp.ndarray,
    targets: jnp.ndarray = None,
    alpha: jax.Array = 1.0,
    use_mtp: bool = True,
    return_loop_probs: bool = False,
    return_logits: bool = True,
    fp8_train: bool = False,
    fsdp_axis: str = None,
    fsdp_mask: dict = None,
):
    alpha_arr = jnp.asarray(alpha, dtype=jnp.float32)
    fm = fsdp_mask if fsdp_axis is not None else None
    B, L = idx.shape
    eos_id = getattr(cfg, "eos_id", None)
    if eos_id is not None:
        is_eos = idx == eos_id
        if L > 1:
            doc_start = jnp.concatenate([jnp.ones((B, 1), dtype=jnp.int32), is_eos[:, :-1].astype(jnp.int32)], axis=1)
        else:
            doc_start = jnp.ones((B, 1), dtype=jnp.int32)
        doc_id = jnp.cumsum(doc_start, axis=1)
        tgt_doc_id = doc_id + is_eos.astype(jnp.int32)
    else:
        doc_id = None
        tgt_doc_id = None

    emb_w = _fsdp_gather_leaf(params["byte_emb"]["weight"], fm["byte_emb"]["weight"] if fm else False, fsdp_axis)
    h = emb_w[idx]
    backbone_state = state["backbone"]
    need_cmtp = (
        (targets is not None)
        and use_mtp
        and (cfg.chunk_mtp_weight > 0.0)
        and ("chunk_mtp_head" in params)
    )
    stage_m = fm["stage"] if fm is not None else None
    if need_cmtp:
        dec_h, ratio_loss, avg_loads, loop_probs, stage_stats, chunk_info = _apply_hnet_stage(
            h, params["stage"], backbone_state, cfg,
            stage_idx=0, max_in_len=cfg.seq_len, alpha=alpha_arr,
            valid_mask=None, return_loop_probs=return_loop_probs, return_chunk_info=True,
            fp8_train=fp8_train, fsdp_axis=fsdp_axis, fsdp_mask=stage_m, doc_id=doc_id,
        )
    else:
        dec_h, ratio_loss, avg_loads, loop_probs, stage_stats = _apply_hnet_stage(
            h, params["stage"], backbone_state, cfg,
            stage_idx=0, max_in_len=cfg.seq_len, alpha=alpha_arr,
            valid_mask=None, return_loop_probs=return_loop_probs, return_chunk_info=False,
            fp8_train=fp8_train, fsdp_axis=fsdp_axis, fsdp_mask=stage_m, doc_id=doc_id,
        )
    dec_norm = rms_norm(dec_h, params["out_norm"]["weight"])
    if return_logits or targets is None:
        lm_w = _fsdp_gather_leaf(params["lm_head"]["weight"], fm["lm_head"]["weight"] if fm else False, fsdp_axis)
        logits = _linear(dec_norm, lm_w)
    else:
        logits = None

    loss = None
    main_loss = None
    cmtp_loss = jnp.asarray(0.0, dtype=jnp.float32)
    if targets is not None:
        extra = jnp.asarray(cfg.ratio_loss_weight, dtype=jnp.float32) * ratio_loss
        loss, main_loss = _compute_losses_and_mtp(
            dec_norm, logits, params, targets, extra, use_mtp, fp8_train=fp8_train,
            fsdp_axis=fsdp_axis, fsdp_mask=fm, doc_id=doc_id, tgt_doc_id=tgt_doc_id,
        )
        if need_cmtp:
            o_inner, dst, cur_cap = chunk_info
            K = int(cfg.chunk_mtp_bytes)
            y_full = jnp.concatenate([idx.astype(jnp.int32), targets[:, -1:].astype(jnp.int32)], axis=1)
            pad_ig = jnp.full((B, K), -100, dtype=y_full.dtype)
            y_ext = jnp.concatenate([y_full, pad_ig], axis=1)
            byte_windows = jnp.stack([y_ext[:, j : j + L] for j in range(K)], axis=-1)
            b_idx = jnp.arange(B, dtype=jnp.int32)[:, None]
            if doc_id is not None:
                y_doc_full = jnp.concatenate([doc_id, tgt_doc_id[:, -1:]], axis=1)
                y_doc_ext = jnp.concatenate([y_doc_full, jnp.full((B, K), -1, dtype=jnp.int32)], axis=1)
                win_doc = jnp.stack([y_doc_ext[:, j : j + L] for j in range(K)], axis=-1)
                byte_windows = jnp.where(win_doc == doc_id[..., None], byte_windows, -100)
                c_doc_id = jnp.zeros((B, cur_cap + 1), dtype=jnp.int32).at[b_idx, dst].set(doc_id)[:, :cur_cap]
            else:
                c_doc_id = None

            chunk_targets = jnp.full((B, cur_cap + 1, K), -100, dtype=y_full.dtype).at[b_idx, dst].set(byte_windows)[:, :cur_cap, :]

            c_h = rms_norm(o_inner, params["chunk_mtp_norm"]["weight"])
            head_w = _fsdp_gather_leaf(
                params["chunk_mtp_head"]["weight"],
                fm["chunk_mtp_head"]["weight"] if fm else False,
                fsdp_axis,
            )
            n_h = len(params["chunk_mtp_projs"])
            cmtp_total = jnp.asarray(0.0, dtype=jnp.float32)
            active_h = 0
            for h_idx in range(n_h):
                shift = h_idx + 1
                if cur_cap <= shift:
                    break
                hs = str(h_idx)
                proj_w = _fsdp_gather_leaf(
                    params["chunk_mtp_projs"][hs]["0"]["weight"],
                    fm["chunk_mtp_projs"][hs]["0"]["weight"] if fm else False,
                    fsdp_axis,
                )
                c_h = c_h + jax.nn.silu(_linear(c_h, proj_w))
                ct_s = chunk_targets[:, shift:, :]
                if c_doc_id is not None:
                    same_c = (c_doc_id[:, shift:] == c_doc_id[:, :-shift]) & (c_doc_id[:, :-shift] > 0)
                    ct_s = jnp.where(same_c[..., None], ct_s, -100)
                cmtp_h = chunked_linear_ce_jax(
                    c_h[:, :-shift, :],
                    head_w,
                    ct_s,
                    chunk_size=1024,
                    ignore_index=-100,
                    k_per_row=K,
                )
                cmtp_total = cmtp_total + cmtp_h
                active_h += 1
            if active_h > 0:
                cmtp_loss = cmtp_total / float(active_h)
                loss = loss + jnp.asarray(cfg.chunk_mtp_weight, dtype=jnp.float32) * cmtp_loss

    aux = {
        "avg_expert_load": jax.lax.stop_gradient(avg_loads[0]),
        "all_expert_loads": jax.lax.stop_gradient(avg_loads),
        "loop_probs": loop_probs,
        "stage_stats": stage_stats,
        "chunk_mtp_loss": jax.lax.stop_gradient(cmtp_loss),
    }
    return logits, loss, main_loss, aux


def init_jax_model(version: str, config, key: jax.Array, dtype=jnp.bfloat16):
    cfg = _coerce_cfg(version, config)
    if isinstance(cfg, JaxV2Config):
        return init_v2_params(cfg, key, dtype=dtype), cfg
    return init_v1_params(cfg, key, dtype=dtype), cfg


_FP4_EXCLUDED_PARTS = frozenset({
    "byte_emb", "step_emb", "patch_in_pos", "dec_in_patch_pos",
    "lm_head", "chunk_router", "chunk_mtp_projs", "chunk_mtp_head",
})


def _fp4_e2m1_impl(x: jnp.ndarray, group_size: int = 16) -> jnp.ndarray:
    orig_shape = x.shape
    orig_dtype = x.dtype
    n = x.size
    x_flat = x.reshape(-1).astype(jnp.float32)
    pad = (group_size - (n % group_size)) % group_size
    if pad > 0:
        x_pad = jnp.concatenate([x_flat, jnp.zeros((pad,), dtype=jnp.float32)], axis=0)
    else:
        x_pad = x_flat
    blocks = x_pad.reshape(-1, group_size)
    amax = jnp.max(jnp.abs(blocks), axis=1, keepdims=True)
    scale = jnp.maximum(amax / 6.0, 1e-8).astype(jnp.bfloat16).astype(jnp.float32)
    ax = jnp.abs(blocks) / scale
    q = jnp.where(
        ax <= 0.25, 0.0,
        jnp.where(
            ax <= 0.75, 0.5,
            jnp.where(
                ax <= 1.25, 1.0,
                jnp.where(
                    ax <= 1.75, 1.5,
                    jnp.where(
                        ax <= 2.50, 2.0,
                        jnp.where(
                            ax <= 3.50, 3.0,
                            jnp.where(ax <= 5.00, 4.0, 6.0),
                        ),
                    ),
                ),
            ),
        ),
    )
    out_blocks = jnp.where(blocks < 0.0, -q, q) * scale
    return out_blocks.reshape(-1)[:n].reshape(orig_shape).astype(orig_dtype)


@partial(jax.custom_vjp, nondiff_argnums=(1,))
def jax_fp4_e2m1_fakequant(x: jnp.ndarray, group_size: int = 16) -> jnp.ndarray:
    """NVFP4 E2M1 (Block=16, BF16 olcek) + Straight-Through Estimator (STE)."""
    return _fp4_e2m1_impl(x, group_size)


def _fp4_fakequant_fwd(x: jnp.ndarray, group_size: int):
    return _fp4_e2m1_impl(x, group_size), None


def _fp4_fakequant_bwd(_group_size: int, _res, g: jnp.ndarray):
    return (g,)


jax_fp4_e2m1_fakequant.defvjp(_fp4_fakequant_fwd, _fp4_fakequant_bwd)


def _is_fp4_quantizable_path(path: str, arr: jnp.ndarray) -> bool:
    if arr.ndim == 3:
        return True
    if arr.ndim != 2:
        return False
    parts = path.split(".")
    if parts[-1] != "weight":
        return False
    return not any(p in _FP4_EXCLUDED_PARTS for p in parts)


def quantize_params_fp4_qad_jax(params: dict, ste: bool = True) -> dict:
    """QADLinear ve MoE uzman (W1, W2) agirliklarina NVFP4 E2M1 uygular (chunk_router/lm_head BF16 kalir)."""
    q_fn = jax_fp4_e2m1_fakequant if ste else _fp4_e2m1_impl
    return _walk_map_with_path(
        params,
        lambda path, arr: q_fn(arr, 16) if _is_fp4_quantizable_path(path, arr) else arr,
    )


def bake_fp4_params_jax(params: dict) -> dict:
    """Inference oncesi agirliklari bir kez NVFP4 E2M1'e pisirir (eval weight baking)."""
    return quantize_params_fp4_qad_jax(params, ste=False)


def apply_jax_model(
    version: str,
    params: dict,
    state: dict,
    cfg,
    idx: jnp.ndarray,
    targets: jnp.ndarray = None,
    alpha: jax.Array = 1.0,
    use_mtp: bool = True,
    return_loop_probs: bool = False,
    return_logits: bool = True,
    fp4_qad: bool = False,
    fp8_train: bool = False,
    fsdp_axis: str = None,
    fsdp_mask: dict = None,
):
    eff_params = quantize_params_fp4_qad_jax(params, ste=True) if fp4_qad else params
    ver = str(version).lower().strip()
    use_fp8 = bool(fp8_train) and (not fp4_qad)
    if ver in ("v2", "v2.0", "2"):
        return apply_v2(
            eff_params, state, cfg, idx,
            targets=targets, alpha=alpha, use_mtp=use_mtp,
            return_loop_probs=return_loop_probs, return_logits=return_logits,
            fp8_train=use_fp8, fsdp_axis=fsdp_axis, fsdp_mask=fsdp_mask,
        )
    return apply_v1(
        eff_params, state, cfg, idx,
        targets=targets, alpha=alpha, use_mtp=use_mtp, return_loop_probs=return_loop_probs,
        fp8_train=use_fp8, fsdp_axis=fsdp_axis, fsdp_mask=fsdp_mask,
    )


def update_moe_biases_jax(
    version: str,
    state: dict,
    avg_load: jnp.ndarray,
    cfg,
    bias_lr: jax.Array = 5e-3,
    all_loads: jnp.ndarray = None,
) -> dict:
    """DeepSeek-V4.1 Aux-Loss-Free: gradyansız MoE uzman bias güncellemesi (tüm core katmanları + cooldown)."""
    target = cfg.top_k / float(cfg.num_experts)
    blr = jnp.asarray(bias_lr, dtype=jnp.float32)
    ver = str(version).lower().strip()
    if ver in ("v2", "v2.0", "2"):
        load0 = all_loads[0] if all_loads is not None else avg_load
        cur0 = state["backbone"]["core"]["moe"]
        new_bias0 = jnp.clip(cur0["expert_bias"] + jnp.sign(target - load0) * blr, -4.0, 4.0)
        bb_state = {"core": {"moe": {"expert_bias": new_bias0, "last_expert_load": load0}}}
        if "extra_cores" in state["backbone"]:
            extra = {}
            for i in range(len(state["backbone"]["extra_cores"])):
                k_s = str(i)
                cur_i = state["backbone"]["extra_cores"][k_s]["moe"]
                load_i = all_loads[i + 1] if (all_loads is not None and all_loads.shape[0] > i + 1) else load0
                nb_i = jnp.clip(cur_i["expert_bias"] + jnp.sign(target - load_i) * blr, -4.0, 4.0)
                extra[k_s] = {"moe": {"expert_bias": nb_i, "last_expert_load": load_i}}
            bb_state["extra_cores"] = extra
        return {"backbone": bb_state}
    cur = state["core"]["moe"]
    delta = jnp.sign(target - avg_load) * blr
    new_bias = jnp.clip(cur["expert_bias"] + delta, -4.0, 4.0)
    return {"core": {"moe": {"expert_bias": new_bias, "last_expert_load": avg_load}}}


# =========================================================
# 5. BF16+SR Muon Hybrid Optimizer & Eğitim İçi 3 -> 2 Katlama
# =========================================================
def bf16_sr_cast(x_f32: jnp.ndarray, key: jax.Array) -> jnp.ndarray:
    """Bit-seviyesi Stochastic Rounding: FP32 -> BF16 (yuvarlama kayması sıfır)."""
    xf = x_f32.astype(jnp.float32)
    bits = jax.lax.bitcast_convert_type(xf, jnp.uint32)
    is_finite = (bits & jnp.uint32(0x7F800000)) != jnp.uint32(0x7F800000)
    rand16 = jax.random.bits(key, shape=xf.shape, dtype=jnp.uint32) & jnp.uint32(0x0000FFFF)
    sr_bits = (bits + rand16) & jnp.uint32(0xFFFF0000)
    out_bits = jnp.where(is_finite, sr_bits, bits)
    return jax.lax.bitcast_convert_type(out_bits, jnp.float32).astype(jnp.bfloat16)


def zeropower_via_newtonschulz5_jax(G: jnp.ndarray, steps: int = 5) -> jnp.ndarray:
    """2D (M, N) veya 3D MoE (E, M, N) için BF16 Newton-Schulz ortogonalizasyonu."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    is_2d = G.ndim == 2
    X = G[None, ...] if is_2d else G
    X = X.astype(jnp.bfloat16)
    transposed = X.shape[-2] > X.shape[-1]
    if transposed:
        X = jnp.swapaxes(X, -2, -1)
    norms = jnp.maximum(jnp.linalg.norm(X.astype(jnp.float32), axis=(-2, -1), keepdims=True), 1e-7).astype(jnp.bfloat16)
    X = X / norms
    for _ in range(steps):
        A = jnp.matmul(X, jnp.swapaxes(X, -2, -1))
        B = b * A + c * jnp.matmul(A, A)
        X = a * X + jnp.matmul(B, X)
    if transposed:
        X = jnp.swapaxes(X, -2, -1)
    return X[0] if is_2d else X


_ADAM_KEYWORDS = ("emb", "lm_head", "chunk_mtp_head", "router", "chunk_router", "head_gate", "patch_pool", "conv_w", "norm")


def is_muon_param(path_str: str, arr: jnp.ndarray) -> bool:
    if any(kw in path_str for kw in _ADAM_KEYWORDS):
        return False
    return arr.ndim == 3 or (arr.ndim == 2 and min(arr.shape) >= 32)


def _walk_map_with_path(tree, fn, prefix=""):
    if isinstance(tree, dict):
        return {k: _walk_map_with_path(v, fn, f"{prefix}.{k}" if prefix else str(k)) for k, v in tree.items()}
    return fn(prefix, tree)


def _walk_map2_with_path(tree1, tree2, fn, prefix=""):
    if isinstance(tree1, dict):
        return {
            k: _walk_map2_with_path(tree1[k], tree2[k], fn, f"{prefix}.{k}" if prefix else str(k))
            for k in tree1.keys()
        }
    return fn(prefix, tree1, tree2)


def _init_leaf_opt_state(path: str, p: jnp.ndarray):
    buf_dtype = jnp.bfloat16 if p.dtype == jnp.bfloat16 else jnp.float32
    if is_muon_param(path, p):
        return {"buf": jnp.zeros_like(p, dtype=buf_dtype)}
    return {
        "m": jnp.zeros_like(p, dtype=buf_dtype),
        "v": jnp.zeros_like(p, dtype=jnp.float32),
    }


def init_muon_hybrid_state(params: dict) -> dict:
    return {
        "step": jnp.asarray(0, dtype=jnp.int32),
        "pstate": _walk_map_with_path(params, _init_leaf_opt_state),
    }


def fold_params_and_opt(params: dict, opt_state: dict = None):
    """
    Tüm FoldableFFN ({w1, w2, w3}) bloklarını fiziksel 2-katmanlı yapıya ({w1, w_down_folded}) katlar
    ve hayatta kalan parametrelerin optimizer state'lerini birebir korur.
    """
    def _fold_pair(p_node, o_node, path=""):
        if isinstance(p_node, dict):
            if set(p_node.keys()) == {"w1", "w2", "w3"} and isinstance(p_node["w1"], dict) and "weight" in p_node["w1"]:
                w1 = p_node["w1"]["weight"]
                w2 = p_node["w2"]["weight"]
                w3 = p_node["w3"]["weight"]
                w_down = (w3.astype(jnp.float32) @ w2.astype(jnp.float32)).astype(w1.dtype)
                new_p = {"w1": p_node["w1"], "w_down_folded": {"weight": w_down}}
                if o_node is None:
                    return new_p, None
                down_path = f"{path}.w_down_folded.weight" if path else "w_down_folded.weight"
                new_o = {"w1": o_node["w1"], "w_down_folded": {"weight": _init_leaf_opt_state(down_path, w_down)}}
                return new_p, new_o

            new_p = {}
            new_o = {} if o_node is not None else None
            for k, pv in p_node.items():
                sub_path = f"{path}.{k}" if path else str(k)
                ov = o_node[k] if o_node is not None else None
                fp, fo = _fold_pair(pv, ov, sub_path)
                new_p[k] = fp
                if new_o is not None:
                    new_o[k] = fo
            return new_p, new_o
        return p_node, o_node

    folded_p, folded_pstate = _fold_pair(params, opt_state["pstate"] if opt_state is not None else None)
    if opt_state is None:
        return folded_p, None
    return folded_p, {"step": opt_state["step"], "pstate": folded_pstate}


def muon_hybrid_step(
    params: dict,
    grads: dict,
    opt_state: dict,
    lr_scale: jax.Array,
    key: jax.Array,
    lr: float = 8e-3,
    momentum: float = 0.95,
    adam_lr: float = 2.5e-3,
    adam_betas: tuple = (0.9, 0.95),
    weight_decay: float = 1e-2,
    use_sr: bool = True,
    ns_steps: int = 5,
    grad_clip: float = 1.0,
    fsdp_axis: str = None,
    fsdp_mask: dict = None,
    dp_n: int = 1,
):
    """Saf fonksiyonel @jax.jit uyumlu BF16+SR Muon + AdamW hibrit adımı (FSDP/ZeRO-3 sharded destekli)."""
    # Yol sırasına göre her parametreye deterministik PRNG key ata + Muon kanonik şekil gruplaması
    flat_items = []

    def _collect_all(p_t, g_t, s_t, m_t, prefix=""):
        if isinstance(p_t, dict):
            for k in p_t.keys():
                sub = f"{prefix}.{k}" if prefix else str(k)
                _collect_all(p_t[k], g_t[k], s_t[k], m_t[k] if isinstance(m_t, dict) else None, sub)
        else:
            flat_items.append((prefix, p_t, g_t, s_t, bool(m_t) if fsdp_axis is not None else False))

    _collect_all(params, grads, opt_state["pstate"], fsdp_mask)

    if fsdp_axis is not None:
        sh_sq = sum(
            (jnp.sum(g.astype(jnp.float32) ** 2) for _, _, g, _, sh in flat_items if sh),
            jnp.asarray(0.0, dtype=jnp.float32),
        )
        rep_sq = sum(
            (jnp.sum(g.astype(jnp.float32) ** 2) for _, _, g, _, sh in flat_items if not sh),
            jnp.asarray(0.0, dtype=jnp.float32),
        )
        sq_norm = jax.lax.psum(sh_sq, fsdp_axis) + rep_sq
        rank = jax.lax.axis_index(fsdp_axis)
    else:
        sq_norm = sum(jnp.sum(g.astype(jnp.float32) ** 2) for _, _, g, _, _ in flat_items)
        rank = None

    gnorm = jnp.sqrt(sq_norm + 1e-12)
    clip_coef = jnp.minimum(1.0, grad_clip / jnp.maximum(gnorm, 1e-6))

    step_num = opt_state["step"] + 1
    lr_scale_f = jnp.asarray(lr_scale, dtype=jnp.float32)
    muon_lr_eff = jnp.asarray(lr, dtype=jnp.float32) * lr_scale_f
    adam_lr_eff = jnp.asarray(adam_lr, dtype=jnp.float32) * lr_scale_f
    b1, b2 = adam_betas
    bc1 = jnp.asarray(1.0, dtype=jnp.float32) - jnp.power(jnp.asarray(b1, dtype=jnp.float32), step_num.astype(jnp.float32))
    bc2 = jnp.asarray(1.0, dtype=jnp.float32) - jnp.power(jnp.asarray(b2, dtype=jnp.float32), step_num.astype(jnp.float32))
    step_size_adam = adam_lr_eff / bc1

    out_leaves = {}
    muon_groups = {}

    for idx, (path, p, g, st, is_sharded) in enumerate(flat_items):
        p_key = jax.random.fold_in(key, idx)
        if is_sharded and rank is not None:
            p_key = jax.random.fold_in(p_key, rank)
        gf = g.astype(jnp.float32) * clip_coef
        pf = p.astype(jnp.float32)

        if "buf" in st:
            buf_f = st["buf"].astype(jnp.float32) * momentum + gf
            g_nest = gf + momentum * buf_f
            if p.dtype == jnp.bfloat16:
                k_p, k_b = jax.random.split(p_key)
                buf_out = bf16_sr_cast(buf_f, k_b) if use_sr else buf_f.astype(jnp.bfloat16)
            else:
                k_p = p_key
                buf_out = buf_f.astype(st["buf"].dtype)

            if is_sharded and p.ndim == 2:
                local_r, c = p.shape[0], p.shape[1]
                r = local_r * int(dp_n)
                cnt = 1
                g_full = jax.lax.all_gather(g_nest.astype(jnp.bfloat16), fsdp_axis, axis=0, tiled=True)
                g_mat = g_full.reshape(1, r, c)
                is_2d_sh = True
            else:
                r, c = p.shape[-2], p.shape[-1]
                local_r = r
                cnt = int(p.size) // (r * c)
                g_mat = g_nest.reshape(cnt, r, c).astype(jnp.bfloat16)
                is_2d_sh = False

            if r > c:
                g_mat = jnp.swapaxes(g_mat, -2, -1)
                canon = (c, r)
            else:
                canon = (r, c)
            muon_groups.setdefault(canon, []).append((path, p, pf, k_p, buf_out, r, c, cnt, g_mat, is_2d_sh, local_r))
        else:
            m_new = b1 * st["m"].astype(jnp.float32) + (1.0 - b1) * gf
            v_new = b2 * st["v"].astype(jnp.float32) + (1.0 - b2) * (gf * gf)
            denom = jnp.sqrt(v_new / bc2) + 1e-8
            p_new = pf * (1.0 - adam_lr_eff * weight_decay) - step_size_adam * (m_new / denom)
            if p.dtype == jnp.bfloat16:
                k_p, k_m = jax.random.split(p_key)
                p_out = bf16_sr_cast(p_new, k_p) if use_sr else p_new.astype(jnp.bfloat16)
                m_out = bf16_sr_cast(m_new, k_m) if use_sr else m_new.astype(jnp.bfloat16)
            else:
                p_out = p_new.astype(p.dtype)
                m_out = m_new.astype(st["m"].dtype)
            out_leaves[path] = (p_out, {"m": m_out, "v": v_new})

    # Kanonik (min_d, max_d) grup başına TEK batched Newton-Schulz
    for (min_d, max_d), items in muon_groups.items():
        stacked = jnp.concatenate([it[8] for it in items], axis=0)
        u_stacked = zeropower_via_newtonschulz5_jax(stacked, steps=ns_steps).astype(jnp.float32)
        pos = 0
        for path, p, pf, k_p, buf_out, r, c, cnt, _, is_2d_sh, local_r in items:
            upd = u_stacked[pos : pos + cnt]
            pos += cnt
            if r > c:
                upd = jnp.swapaxes(upd, -2, -1)
            if is_2d_sh:
                upd = jax.lax.dynamic_slice_in_dim(upd[0], rank * local_r, local_r, axis=0)
            else:
                upd = upd.reshape(p.shape)
            rms_scale = 0.2 * math.sqrt(max(r, c))
            p_new = pf * (1.0 - muon_lr_eff * weight_decay) - (muon_lr_eff * rms_scale) * upd
            if p.dtype == jnp.bfloat16:
                p_out = bf16_sr_cast(p_new, k_p) if use_sr else p_new.astype(jnp.bfloat16)
            else:
                p_out = p_new.astype(p.dtype)
            out_leaves[path] = (p_out, {"buf": buf_out})

    def _rebuild(p_t, prefix=""):
        if isinstance(p_t, dict):
            np_dict, ns_dict = {}, {}
            for k, pv in p_t.items():
                sub = f"{prefix}.{k}" if prefix else str(k)
                np_sub, ns_sub = _rebuild(pv, sub)
                np_dict[k] = np_sub
                ns_dict[k] = ns_sub
            return np_dict, ns_dict
        return out_leaves[prefix]

    new_params, new_pstate = _rebuild(params)
    return new_params, {"step": step_num, "pstate": new_pstate}


def count_params_jax(params: dict) -> int:
    return sum(int(x.size) for x in jax.tree_util.tree_leaves(params))


def init_adamw_state_jax(params: dict) -> dict:
    """Saf AdamW+SR optimizer durumu (FP4 QAD ve ince ayar icin)."""
    def _init_leaf(_path: str, p: jnp.ndarray):
        buf_dtype = jnp.bfloat16 if p.dtype == jnp.bfloat16 else jnp.float32
        return {
            "m": jnp.zeros_like(p, dtype=buf_dtype),
            "v": jnp.zeros_like(p, dtype=jnp.float32),
        }

    return {
        "step": jnp.asarray(0, dtype=jnp.int32),
        "pstate": _walk_map_with_path(params, _init_leaf),
    }


def adamw_sr_step_jax(
    params: dict,
    grads: dict,
    opt_state: dict,
    lr: jax.Array,
    key: jax.Array,
    betas: tuple = (0.9, 0.95),
    weight_decay: float = 0.0,
    use_sr: bool = True,
    grad_clip: float = 1.0,
):
    """BF16 bit-seviyesi Stochastic Rounding destekli saf AdamW adimi."""
    leaves_g = jax.tree_util.tree_leaves(grads)
    sq_norm = sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in leaves_g)
    gnorm = jnp.sqrt(sq_norm + 1e-12)
    clip_coef = jnp.minimum(1.0, grad_clip / jnp.maximum(gnorm, 1e-6))

    step_num = opt_state["step"] + 1
    lr_f = jnp.asarray(lr, dtype=jnp.float32)
    b1, b2 = betas
    bc1 = jnp.asarray(1.0, dtype=jnp.float32) - jnp.power(jnp.asarray(b1, dtype=jnp.float32), step_num.astype(jnp.float32))
    bc2 = jnp.asarray(1.0, dtype=jnp.float32) - jnp.power(jnp.asarray(b2, dtype=jnp.float32), step_num.astype(jnp.float32))
    step_size = lr_f / bc1

    flat_items = []

    def _collect(p_t, g_t, s_t, prefix=""):
        if isinstance(p_t, dict):
            for k in p_t.keys():
                sub = f"{prefix}.{k}" if prefix else str(k)
                _collect(p_t[k], g_t[k], s_t[k], sub)
        else:
            flat_items.append((prefix, p_t, g_t, s_t))

    _collect(params, grads, opt_state["pstate"])
    out_leaves = {}
    for idx, (path, p, g, st) in enumerate(flat_items):
        p_key = jax.random.fold_in(key, idx)
        gf = g.astype(jnp.float32) * clip_coef
        pf = p.astype(jnp.float32)
        m_new = b1 * st["m"].astype(jnp.float32) + (1.0 - b1) * gf
        v_new = b2 * st["v"].astype(jnp.float32) + (1.0 - b2) * (gf * gf)
        denom = jnp.sqrt(v_new / bc2) + 1e-8
        p_new = pf * (1.0 - lr_f * weight_decay) - step_size * (m_new / denom)
        if p.dtype == jnp.bfloat16:
            k_p, k_m = jax.random.split(p_key)
            p_out = bf16_sr_cast(p_new, k_p) if use_sr else p_new.astype(jnp.bfloat16)
            m_out = bf16_sr_cast(m_new, k_m) if use_sr else m_new.astype(jnp.bfloat16)
        else:
            p_out = p_new.astype(p.dtype)
            m_out = m_new.astype(st["m"].dtype)
        out_leaves[path] = (p_out, {"m": m_out, "v": v_new})

    def _rebuild(p_t, prefix=""):
        if isinstance(p_t, dict):
            np_dict, ns_dict = {}, {}
            for k, pv in p_t.items():
                sub = f"{prefix}.{k}" if prefix else str(k)
                np_sub, ns_sub = _rebuild(pv, sub)
                np_dict[k] = np_sub
                ns_dict[k] = ns_sub
            return np_dict, ns_dict
        return out_leaves[prefix]

    new_params, new_pstate = _rebuild(params)
    return new_params, {"step": step_num, "pstate": new_pstate}


def chunked_kl_ce_loss_jax(
    t_logits: jnp.ndarray,
    s_logits: jnp.ndarray,
    targets: jnp.ndarray,
    temp: float = 1.5,
    beta_kl: float = 0.7,
    chunk_size: int = 1024,
):
    """PyTorch train_fp4_qad ile birebir chunked KL + CE damıtma kaybi."""
    B, L, V = s_logits.shape
    N = B * L
    tl_flat = t_logits.reshape(N, V)
    sl_flat = s_logits.reshape(N, V)
    tgt_flat = targets.reshape(N).astype(jnp.int32)
    inv_temp = 1.0 / float(temp)

    @jax.checkpoint
    def _chunk_kl_ce(tl_c, sl_c, tgt_c, m_c):
        log_tp = jax.nn.log_softmax(tl_c.astype(jnp.float32) * inv_temp, axis=-1)
        tp = jnp.exp(log_tp)
        sl_lp_t = jax.nn.log_softmax(sl_c.astype(jnp.float32) * inv_temp, axis=-1)
        kl_tok = jnp.sum(tp * (log_tp - sl_lp_t), axis=-1)
        ce_lp = jax.nn.log_softmax(sl_c.astype(jnp.float32), axis=-1)
        safe_t = jnp.where(m_c > 0.5, tgt_c, 0)
        ce_tok = -jnp.take_along_axis(ce_lp, safe_t[:, None], axis=-1)[:, 0]
        return jnp.sum(kl_tok * m_c), jnp.sum(ce_tok * m_c), jnp.sum(m_c)

    if N <= chunk_size:
        kl_sum, ce_sum, cnt_sum = _chunk_kl_ce(tl_flat, sl_flat, tgt_flat, jnp.ones((N,), dtype=jnp.float32))
    else:
        n_chunks = (N + chunk_size - 1) // chunk_size
        pad = n_chunks * chunk_size - N
        m_valid = jnp.ones((N,), dtype=jnp.float32)
        if pad > 0:
            tl_pad = jnp.concatenate([tl_flat, jnp.zeros((pad, V), dtype=tl_flat.dtype)], axis=0)
            sl_pad = jnp.concatenate([sl_flat, jnp.zeros((pad, V), dtype=sl_flat.dtype)], axis=0)
            tgt_pad = jnp.concatenate([tgt_flat, jnp.zeros((pad,), dtype=jnp.int32)], axis=0)
            m_pad = jnp.concatenate([m_valid, jnp.zeros((pad,), dtype=jnp.float32)], axis=0)
        else:
            tl_pad, sl_pad, tgt_pad, m_pad = tl_flat, sl_flat, tgt_flat, m_valid
        tl_c = tl_pad.reshape(n_chunks, chunk_size, V)
        sl_c = sl_pad.reshape(n_chunks, chunk_size, V)
        tgt_c = tgt_pad.reshape(n_chunks, chunk_size)
        m_c = m_pad.reshape(n_chunks, chunk_size)

        def _body(carry, xs):
            akl, ace, acnt = carry
            dkl, dce, dcnt = _chunk_kl_ce(*xs)
            return (akl + dkl, ace + dce, acnt + dcnt), None

        (kl_sum, ce_sum, cnt_sum), _ = jax.lax.scan(
            _body,
            (jnp.asarray(0.0, dtype=jnp.float32), jnp.asarray(0.0, dtype=jnp.float32), jnp.asarray(0.0, dtype=jnp.float32)),
            (tl_c, sl_c, tgt_c, m_c),
        )

    tot = jnp.maximum(cnt_sum, 1.0)
    kl_loss = (kl_sum / tot) * (float(temp) * float(temp))
    ce_loss = ce_sum / tot
    loss = (1.0 - float(beta_kl)) * ce_loss + float(beta_kl) * kl_loss
    return loss, kl_loss, ce_loss


def fp4_qad_train_step_jax(
    teacher_params: dict,
    student_params: dict,
    state: dict,
    opt_state: dict,
    cfg,
    version: str,
    x: jnp.ndarray,
    y: jnp.ndarray,
    lr: jax.Array,
    key: jax.Array,
    temp: float = 1.5,
    beta_kl: float = 0.7,
    use_sr: bool = True,
    bias_lr: float = 5e-3,
    chunk_size: int = 1024,
):
    """Tek adim JAX NVFP4 E2M1 QAD damıtma (@jax.jit uyumlu)."""
    t_logits, _, _, _ = apply_jax_model(
        version, teacher_params, state, cfg, x,
        targets=None, alpha=0.0, use_mtp=False, fp4_qad=False,
    )
    t_logits = jax.lax.stop_gradient(t_logits)

    def _loss_fn(sp):
        s_logits, _, _, aux = apply_jax_model(
            version, sp, state, cfg, x,
            targets=None, alpha=0.0, use_mtp=False, fp4_qad=True,
        )
        loss, kl_l, ce_l = chunked_kl_ce_loss_jax(
            t_logits, s_logits, y, temp=temp, beta_kl=beta_kl, chunk_size=chunk_size
        )
        return loss, (kl_l, ce_l, aux)

    (loss, (kl_l, ce_l, aux)), grads = jax.value_and_grad(_loss_fn, has_aux=True)(student_params)
    new_params, new_opt = adamw_sr_step_jax(
        student_params, grads, opt_state, lr, key,
        betas=(0.9, 0.95), weight_decay=0.0, use_sr=use_sr, grad_clip=1.0,
    )
    new_state = update_moe_biases_jax(
        version, state, aux["avg_expert_load"], cfg,
        bias_lr=bias_lr, all_loads=aux.get("all_expert_loads"),
    )
    return new_params, new_state, new_opt, loss, kl_l, ce_l


# =========================================================
# 6. TAI-SLM v2 Event-Driven Streaming KV/Conv/EMA Cache (Sabit Şekilli XLA)
# =========================================================
def _rope_at_pos_jax(pos: jax.Array, head_dim: int, base: float = 10000.0):
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (jnp.arange(0, half, dtype=jnp.float32) / float(half)))
    freqs = pos.astype(jnp.float32) * inv_freq
    return jnp.cos(freqs)[None, None, None, :], jnp.sin(freqs)[None, None, None, :]


def _shortconv_prefill_jax(x: jnp.ndarray, p: dict, valid_len: jax.Array = None):
    in_proj = _linear(x, p["in_proj"]["weight"])
    v, gate = jnp.split(in_proj, 2, axis=-1)
    y = jax_gated_shortconv(v, gate, p["conv_w"])
    out = _linear(y, p["out_proj"]["weight"])
    B, S, D = v.shape
    hist_len = p["conv_w"].shape[1] - 1
    if hist_len <= 0:
        hist = jnp.zeros((B, 0, D), dtype=v.dtype)
    else:
        v_len = jnp.asarray(S, dtype=jnp.int32) if valid_len is None else jnp.asarray(valid_len, dtype=jnp.int32)
        v_left = jnp.concatenate([jnp.zeros((B, hist_len, D), dtype=v.dtype), v], axis=1)
        hist = jax.lax.dynamic_slice(v_left, (0, v_len, 0), (B, hist_len, D))
    return out, hist


def _shortconv_step_jax(x_step: jnp.ndarray, p: dict, hist: jnp.ndarray):
    in_proj = _linear(x_step, p["in_proj"]["weight"])
    v, gate = jnp.split(in_proj, 2, axis=-1)
    if hist.shape[1] > 0:
        window = jnp.concatenate([hist, v], axis=1)
        new_hist = window[:, 1:, :]
    else:
        window = v
        new_hist = hist
    w_rev = p["conv_w"][:, ::-1].T.astype(jnp.float32)[None, :, :]
    acc = jnp.sum(window.astype(jnp.float32) * w_rev, axis=1, keepdims=True)
    gf = gate.astype(jnp.float32)
    y = (acc * (gf * jax.nn.sigmoid(gf))).astype(x_step.dtype)
    return _linear(y, p["out_proj"]["weight"]), new_hist


def _attn_prefill_jax(
    x: jnp.ndarray,
    p: dict,
    n_heads: int,
    window_size: int = None,
    max_cache_len: int = None,
    n_kv_heads: int = None,
    rope_theta: float = 10000.0,
    rope_cache: tuple = None,
    valid_len: jax.Array = None,
):
    B, S, D = x.shape
    head_dim = D // n_heads
    n_kv = n_heads if n_kv_heads is None else int(n_kv_heads)
    partial_ratio = 1.0 if window_size is not None else 0.5
    cos, sin = rope_cache if rope_cache is not None else build_rope_cache(S, head_dim, base=rope_theta)

    q, k, v = _project_qkv_jax(x, p, n_heads, n_kv_heads=n_kv)
    q = apply_rotary_emb(q, cos, sin, partial_ratio=partial_ratio)
    k = apply_rotary_emb(k, cos, sin, partial_ratio=partial_ratio)
    v_len = jnp.asarray(S, dtype=jnp.int32) if valid_len is None else jnp.asarray(valid_len, dtype=jnp.int32)

    if window_size is not None:
        W = int(window_size)
        if W < S:
            out = jax.nn.dot_product_attention(q, k, v, is_causal=True, local_window_size=(W - 1, 0))
        else:
            out = jax.nn.dot_product_attention(q, k, v, is_causal=True)
        start = jnp.maximum(0, v_len - W)
        r = jnp.arange(W, dtype=jnp.int32)
        t_r = start + jnp.mod(r - start, W)
        valid_r = t_r < v_len
        safe_t = jnp.where(valid_r, t_r, 0)
        zeros_w = jnp.zeros((B, W, n_kv, head_dim), dtype=x.dtype)
        k_win = jnp.where(valid_r[None, :, None, None], k[:, safe_t, :, :], zeros_w)
        v_win = jnp.where(valid_r[None, :, None, None], v[:, safe_t, :, :], zeros_w)
        cache = {"k": k_win, "v": v_win, "pos": v_len}
    else:
        out = jax.nn.dot_product_attention(q, k, v, is_causal=True)
        cap = max(S, int(max_cache_len) if max_cache_len is not None else S + 64)
        vm_kv = (jnp.arange(S, dtype=jnp.int32) < v_len)[None, :, None, None]
        zero_x = jnp.asarray(0, dtype=x.dtype)
        k_clean = jnp.where(vm_kv, k, zero_x)
        v_clean = jnp.where(vm_kv, v, zero_x)
        k_buf = jnp.zeros((B, cap, n_kv, head_dim), dtype=x.dtype).at[:, :S, :, :].set(k_clean)
        v_buf = jnp.zeros((B, cap, n_kv, head_dim), dtype=x.dtype).at[:, :S, :, :].set(v_clean)
        cache = {"k": k_buf, "v": v_buf, "pos": v_len}

    gate = jax.nn.sigmoid(_linear(x, p["head_gate"]["weight"]).astype(jnp.float32)).astype(x.dtype)[..., None]
    out = (out * gate).reshape(B, S, D)
    return _linear(out, p["proj"]["weight"]), cache


def _attn_step_jax(
    x_step: jnp.ndarray,
    p: dict,
    n_heads: int,
    window_size: int,
    cache: dict,
    n_kv_heads: int = None,
    rope_theta: float = 10000.0,
    rope_cs: tuple = None,
):
    B, _, D = x_step.shape
    head_dim = D // n_heads
    n_kv = n_heads if n_kv_heads is None else int(n_kv_heads)
    partial_ratio = 1.0 if window_size is not None else 0.5
    pos = cache["pos"]
    cos, sin = rope_cs if rope_cs is not None else _rope_at_pos_jax(pos, head_dim, base=rope_theta)

    q, k, v = _project_qkv_jax(x_step, p, n_heads, n_kv_heads=n_kv)
    q = apply_rotary_emb(q, cos, sin, partial_ratio=partial_ratio)
    k = apply_rotary_emb(k, cos, sin, partial_ratio=partial_ratio)

    if window_size is not None:
        W = int(window_size)
        slot = pos % W
        k_buf = cache["k"].at[:, slot, :, :].set(k[:, 0, :, :])
        v_buf = cache["v"].at[:, slot, :, :].set(v[:, 0, :, :])
        mask = (jnp.arange(W, dtype=jnp.int32) <= pos)[None, None, None, :]
        out = jax.nn.dot_product_attention(q, k_buf, v_buf, mask=mask, is_causal=False)
    else:
        cap = cache["k"].shape[1]
        write_idx = jnp.minimum(pos, cap - 1)
        k_buf = cache["k"].at[:, write_idx, :, :].set(k[:, 0, :, :])
        v_buf = cache["v"].at[:, write_idx, :, :].set(v[:, 0, :, :])
        mask = (jnp.arange(cap, dtype=jnp.int32) <= write_idx)[None, None, None, :]
        out = jax.nn.dot_product_attention(q, k_buf, v_buf, mask=mask, is_causal=False)

    new_cache = {"k": k_buf, "v": v_buf, "pos": pos + jnp.asarray(1, dtype=jnp.int32)}
    gate = jax.nn.sigmoid(_linear(x_step, p["head_gate"]["weight"]).astype(jnp.float32)).astype(x_step.dtype)[..., None]
    out = (out * gate).reshape(B, 1, D)
    return _linear(out, p["proj"]["weight"]), new_cache


def _moe_step_single_jax(
    x_step: jnp.ndarray,
    step_emb: jnp.ndarray,
    p: dict,
    s: dict,
    alpha: jax.Array,
    top_k: int,
    prev_probs: jnp.ndarray = None,
    cooldown_lambda: float = 0.4,
):
    _, _, D = x_step.shape
    shared_out = jax_foldable_ffn(x_step, p["shared_manager"], alpha, use_ffn_remat=False)

    # Zero-Cat Router + BF16 matmul -> FP32 akümülatör
    rw = p["router"]["weight"].astype(jnp.float32)
    rw_norm = rw * jax.lax.rsqrt(jnp.sum(rw * rw, axis=-1, keepdims=True) + 1e-12)
    w_x = rw_norm[:, :D]
    w_s = rw_norm[:, D:]
    xf = x_step.astype(jnp.float32)
    sf = step_emb.astype(jnp.float32)
    x_sq = jnp.sum(xf * xf, axis=-1, keepdims=True)
    s_sq = jnp.sum(sf * sf, axis=-1, keepdims=True)
    inv_norm = jax.lax.rsqrt(x_sq + s_sq + 1e-12)
    scale = jnp.clip(jnp.exp(p["log_scale"].astype(jnp.float32)), 1.0, 8.0)
    raw_logits = (_linear(xf, w_x) + _linear(sf, w_s)) * (inv_norm * scale)

    sel_logits = raw_logits + s["expert_bias"].astype(jnp.float32)[None, None, :]
    if prev_probs is not None:
        sel_logits = sel_logits - cooldown_lambda * prev_probs

    probs = jax.nn.softmax(raw_logits, axis=-1)
    sel_probs = jax.nn.softmax(sel_logits, axis=-1)
    _, topk_ids = jax.lax.top_k(sel_logits, top_k)
    topk_w = jnp.take_along_axis(probs, topk_ids, axis=-1)
    topk_w = (topk_w / (jnp.sum(topk_w, axis=-1, keepdims=True) + 1e-8)).astype(x_step.dtype)

    ids = topk_ids[0, 0]
    tw = topk_w[0, 0]
    W1_sel = p["W1"][ids]
    W2_sel = p["W2"][ids]
    z1 = jnp.einsum("d,kdh->kh", x_step[0, 0], W1_sel, preferred_element_type=jnp.float32)
    h = jax.nn.silu(z1).astype(x_step.dtype)
    y_k = jnp.einsum("kh,khd->kd", h, W2_sel, preferred_element_type=jnp.float32)
    routed = jnp.sum(y_k * tw.astype(jnp.float32)[:, None], axis=0).astype(x_step.dtype)[None, None, :]
    out = shared_out + p["expert_gate"].astype(x_step.dtype) * routed
    return out, jax.lax.stop_gradient(sel_probs)


def _local_conv_prefill_jax(x: jnp.ndarray, p: dict, alpha: jax.Array, valid_len: jax.Array = None):
    c, hist = _shortconv_prefill_jax(rms_norm(x, p["n1"]["weight"]), p["conv"], valid_len=valid_len)
    x = x + c
    x = x + jax_foldable_ffn(rms_norm(x, p["n2"]["weight"]), p["ffn"], alpha, use_ffn_remat=False)
    return x, hist


def _local_conv_step_jax(x_step: jnp.ndarray, p: dict, hist: jnp.ndarray, alpha: jax.Array):
    c, new_hist = _shortconv_step_jax(rms_norm(x_step, p["n1"]["weight"]), p["conv"], hist)
    x = x_step + c
    x = x + jax_foldable_ffn(rms_norm(x, p["n2"]["weight"]), p["ffn"], alpha, use_ffn_remat=False)
    return x, new_hist


def _sandwich_prefill_jax(
    x: jnp.ndarray,
    p: dict,
    n_heads: int,
    alpha: jax.Array,
    max_cache_len: int = None,
    n_kv_heads: int = None,
    rope_theta: float = 10000.0,
    rope_cache: tuple = None,
    valid_len: jax.Array = None,
):
    h_attn, kv = _attn_prefill_jax(
        rms_norm(x, p["pre_norm1"]["weight"]), p["attn"], n_heads,
        window_size=None, max_cache_len=max_cache_len,
        n_kv_heads=n_kv_heads, rope_theta=rope_theta, rope_cache=rope_cache,
        valid_len=valid_len,
    )
    x = x + _opt_norm(h_attn, p, "post_norm1")
    h_ffn = jax_foldable_ffn(rms_norm(x, p["pre_norm2"]["weight"]), p["ffn"], alpha, use_ffn_remat=False)
    x = x + _opt_norm(h_ffn, p, "post_norm2")
    return x, kv


def _sandwich_step_jax(
    x_step: jnp.ndarray,
    p: dict,
    n_heads: int,
    alpha: jax.Array,
    kv: dict,
    n_kv_heads: int = None,
    rope_theta: float = 10000.0,
    rope_cs: tuple = None,
):
    h_attn, new_kv = _attn_step_jax(
        rms_norm(x_step, p["pre_norm1"]["weight"]), p["attn"], n_heads,
        None, kv, n_kv_heads=n_kv_heads, rope_theta=rope_theta, rope_cs=rope_cs,
    )
    x = x_step + _opt_norm(h_attn, p, "post_norm1")
    h_ffn = jax_foldable_ffn(rms_norm(x, p["pre_norm2"]["weight"]), p["ffn"], alpha, use_ffn_remat=False)
    x = x + _opt_norm(h_ffn, p, "post_norm2")
    return x, new_kv


def _core_prefill_jax(
    x: jnp.ndarray,
    step_emb: jnp.ndarray,
    p: dict,
    s: dict,
    alpha: jax.Array,
    n_heads: int,
    num_experts: int,
    top_k: int,
    swa_window: int,
    prev_state: jnp.ndarray = None,
    prev_probs: jnp.ndarray = None,
    detach_moe_input: bool = True,
    n_kv_heads: int = None,
    rope_theta: float = 10000.0,
    swa_rope_cache: tuple = None,
    valid_len: jax.Array = None,
    valid_mask: jnp.ndarray = None,
):
    if prev_state is not None and "cross_pass_gate" in p:
        gate_in = jnp.concatenate([x, prev_state], axis=-1)
        g_msg = jax.nn.sigmoid(_linear(gate_in, p["cross_pass_gate"]["weight"]).astype(jnp.float32)).astype(x.dtype)
        x = x + jnp.asarray(0.25, dtype=x.dtype) * g_msg * prev_state

    c1, h1 = _shortconv_prefill_jax(rms_norm(x + step_emb, p["n_c1_in"]["weight"]), p["conv1"], valid_len=valid_len)
    x = x + _opt_norm(c1, p, "n_c1_out")
    loop_cache = {"conv1": h1}
    if "conv2" in p:
        c2, h2 = _shortconv_prefill_jax(rms_norm(x, p["n_c2_in"]["weight"]), p["conv2"], valid_len=valid_len)
        x = x + _opt_norm(c2, p, "n_c2_out")
        loop_cache["conv2"] = h2
    sa, swa_kv = _attn_prefill_jax(
        rms_norm(x, p["n_swa_in"]["weight"]), p["swa"], n_heads,
        window_size=swa_window, n_kv_heads=n_kv_heads, rope_theta=rope_theta,
        rope_cache=swa_rope_cache, valid_len=valid_len,
    )
    x = x + _opt_norm(sa, p, "n_swa_out")
    loop_cache["swa"] = swa_kv
    moe_out, cur_probs, _ = jax_hierarchical_moe(
        rms_norm(x, p["n_moe_in"]["weight"]), step_emb, p["moe"], s,
        alpha=alpha, num_experts=num_experts, top_k=top_k, prev_probs=prev_probs, valid_mask=valid_mask,
        detach_input=detach_moe_input, use_ffn_remat=False,
    )
    x = x + _opt_norm(moe_out, p, "n_moe_out")
    return x, cur_probs, loop_cache


def _core_step_jax(
    x_step: jnp.ndarray,
    step_emb: jnp.ndarray,
    p: dict,
    s: dict,
    loop_cache: dict,
    alpha: jax.Array,
    n_heads: int,
    top_k: int,
    swa_window: int,
    prev_state: jnp.ndarray = None,
    prev_probs: jnp.ndarray = None,
    n_kv_heads: int = None,
    rope_theta: float = 10000.0,
    swa_rope_cs: tuple = None,
):
    if prev_state is not None and "cross_pass_gate" in p:
        gate_in = jnp.concatenate([x_step, prev_state], axis=-1)
        g_msg = jax.nn.sigmoid(_linear(gate_in, p["cross_pass_gate"]["weight"]).astype(jnp.float32)).astype(x_step.dtype)
        x_step = x_step + jnp.asarray(0.25, dtype=x_step.dtype) * g_msg * prev_state

    c1, h1 = _shortconv_step_jax(rms_norm(x_step + step_emb, p["n_c1_in"]["weight"]), p["conv1"], loop_cache["conv1"])
    x = x_step + _opt_norm(c1, p, "n_c1_out")
    new_lc = {"conv1": h1}
    if "conv2" in p:
        c2, h2 = _shortconv_step_jax(rms_norm(x, p["n_c2_in"]["weight"]), p["conv2"], loop_cache["conv2"])
        x = x + _opt_norm(c2, p, "n_c2_out")
        new_lc["conv2"] = h2
    sa, swa_kv = _attn_step_jax(
        rms_norm(x, p["n_swa_in"]["weight"]), p["swa"], n_heads,
        swa_window, loop_cache["swa"], n_kv_heads=n_kv_heads, rope_theta=rope_theta,
        rope_cs=swa_rope_cs,
    )
    x = x + _opt_norm(sa, p, "n_swa_out")
    new_lc["swa"] = swa_kv
    moe_out, cur_probs = _moe_step_single_jax(
        rms_norm(x, p["n_moe_in"]["weight"]), step_emb, p["moe"], s,
        alpha=alpha, top_k=top_k, prev_probs=prev_probs,
    )
    x = x + _opt_norm(moe_out, p, "n_moe_out")
    return x, cur_probs, new_lc


def _backbone_prefill_jax(
    z: jnp.ndarray,
    bp: dict,
    backbone_state: dict,
    alpha: jax.Array,
    n_heads: int,
    num_experts: int,
    top_k: int,
    num_loops: int,
    swa_window: int,
    max_cache_len: int,
    detach_moe_input: bool = True,
    n_kv_heads: int = None,
    rope_theta: float = 10000.0,
    valid_len: jax.Array = None,
    valid_mask: jnp.ndarray = None,
):
    head_dim = z.shape[-1] // n_heads
    g_rope = build_rope_cache(z.shape[1], head_dim, base=rope_theta)
    g, pre_kv = _sandwich_prefill_jax(
        z, bp["prelude"], n_heads, alpha, max_cache_len=max_cache_len,
        n_kv_heads=n_kv_heads, rope_theta=rope_theta, rope_cache=g_rope,
        valid_len=valid_len,
    )
    extra_pre_kvs = []
    if "extra_preludes" in bp:
        for i in range(len(bp["extra_preludes"])):
            g, ekv = _sandwich_prefill_jax(
                g, bp["extra_preludes"][str(i)], n_heads, alpha, max_cache_len=max_cache_len,
                n_kv_heads=n_kv_heads, rope_theta=rope_theta, rope_cache=g_rope,
                valid_len=valid_len,
            )
            extra_pre_kvs.append(ekv)

    cores_p = [bp["core"]]
    cores_s = [backbone_state["core"]["moe"]]
    if "extra_cores" in bp:
        for i in range(len(bp["extra_cores"])):
            cores_p.append(bp["extra_cores"][str(i)])
            cores_s.append(backbone_state["extra_cores"][str(i)]["moe"])

    n_cores = len(cores_p)
    prev_states = [None] * n_cores
    prev_probs_list = [None] * n_cores
    loop_caches = []
    for t in range(num_loops):
        s_emb = bp["step_emb"]["weight"][t][None, None, :]
        for c_idx in range(n_cores):
            g_in = g
            g, cur_probs, l_cache = _core_prefill_jax(
                g, s_emb, cores_p[c_idx], cores_s[c_idx],
                alpha=alpha, n_heads=n_heads, num_experts=num_experts, top_k=top_k,
                swa_window=swa_window, prev_state=prev_states[c_idx], prev_probs=prev_probs_list[c_idx],
                detach_moe_input=detach_moe_input, n_kv_heads=n_kv_heads, rope_theta=rope_theta,
                swa_rope_cache=g_rope, valid_len=valid_len, valid_mask=valid_mask,
            )
            loop_caches.append(l_cache)
            prev_states[c_idx] = g_in
            prev_probs_list[c_idx] = cur_probs

    g, post_kv = _sandwich_prefill_jax(
        g, bp["postlude"], n_heads, alpha, max_cache_len=max_cache_len,
        n_kv_heads=n_kv_heads, rope_theta=rope_theta, rope_cache=g_rope,
        valid_len=valid_len,
    )
    extra_post_kvs = []
    if "extra_postludes" in bp:
        for i in range(len(bp["extra_postludes"])):
            g, ekv = _sandwich_prefill_jax(
                g, bp["extra_postludes"][str(i)], n_heads, alpha, max_cache_len=max_cache_len,
                n_kv_heads=n_kv_heads, rope_theta=rope_theta, rope_cache=g_rope,
                valid_len=valid_len,
            )
            extra_post_kvs.append(ekv)
    g = rms_norm(g, bp["global_out_norm"]["weight"])
    cache = {"prelude": pre_kv, "loops": loop_caches, "postlude": post_kv}
    if extra_pre_kvs:
        cache["extra_preludes"] = extra_pre_kvs
    if extra_post_kvs:
        cache["extra_postludes"] = extra_post_kvs
    return g, cache


def _backbone_step_jax(
    z_step: jnp.ndarray,
    bp: dict,
    backbone_state: dict,
    cache: dict,
    alpha: jax.Array,
    n_heads: int,
    top_k: int,
    num_loops: int,
    swa_window: int,
    n_kv_heads: int = None,
    rope_theta: float = 10000.0,
):
    head_dim = z_step.shape[-1] // n_heads
    step_rope = _rope_at_pos_jax(cache["prelude"]["pos"], head_dim, base=rope_theta)
    g, new_pre_kv = _sandwich_step_jax(
        z_step, bp["prelude"], n_heads, alpha, cache["prelude"],
        n_kv_heads=n_kv_heads, rope_theta=rope_theta, rope_cs=step_rope,
    )
    new_extra_pre = []
    if "extra_preludes" in bp:
        for i in range(len(bp["extra_preludes"])):
            g, ekv = _sandwich_step_jax(
                g, bp["extra_preludes"][str(i)], n_heads, alpha, cache["extra_preludes"][i],
                n_kv_heads=n_kv_heads, rope_theta=rope_theta, rope_cs=step_rope,
            )
            new_extra_pre.append(ekv)

    cores_p = [bp["core"]]
    cores_s = [backbone_state["core"]["moe"]]
    if "extra_cores" in bp:
        for i in range(len(bp["extra_cores"])):
            cores_p.append(bp["extra_cores"][str(i)])
            cores_s.append(backbone_state["extra_cores"][str(i)]["moe"])

    n_cores = len(cores_p)
    prev_states = [None] * n_cores
    prev_probs_list = [None] * n_cores
    new_loop_caches = []
    for t in range(num_loops):
        s_emb = bp["step_emb"]["weight"][t][None, None, :]
        for c_idx in range(n_cores):
            g_in = g
            l_idx = t * n_cores + c_idx
            g, cur_probs, new_lc = _core_step_jax(
                g, s_emb, cores_p[c_idx], cores_s[c_idx], cache["loops"][l_idx],
                alpha=alpha, n_heads=n_heads, top_k=top_k, swa_window=swa_window,
                prev_state=prev_states[c_idx], prev_probs=prev_probs_list[c_idx],
                n_kv_heads=n_kv_heads, rope_theta=rope_theta, swa_rope_cs=step_rope,
            )
            new_loop_caches.append(new_lc)
            prev_states[c_idx] = g_in
            prev_probs_list[c_idx] = cur_probs

    g, new_post_kv = _sandwich_step_jax(
        g, bp["postlude"], n_heads, alpha, cache["postlude"],
        n_kv_heads=n_kv_heads, rope_theta=rope_theta, rope_cs=step_rope,
    )
    new_extra_post = []
    if "extra_postludes" in bp:
        for i in range(len(bp["extra_postludes"])):
            g, ekv = _sandwich_step_jax(
                g, bp["extra_postludes"][str(i)], n_heads, alpha, cache["extra_postludes"][i],
                n_kv_heads=n_kv_heads, rope_theta=rope_theta, rope_cs=step_rope,
            )
            new_extra_post.append(ekv)
    g = rms_norm(g, bp["global_out_norm"]["weight"])
    new_cache = {"prelude": new_pre_kv, "loops": new_loop_caches, "postlude": new_post_kv}
    if new_extra_pre:
        new_cache["extra_preludes"] = new_extra_pre
    if new_extra_post:
        new_cache["extra_postludes"] = new_extra_post
    return g, new_cache


_JAX_PREFILL_CACHE = {}


def _compute_prefill_inner_cap(
    cfg: JaxV2Config,
    L_pad: int,
    max_cache_chunks: int = None,
    max_new_chunks: int = None,
) -> int:
    cur_in = int(L_pad)
    max_in = int(cfg.seq_len)
    for ratio in cfg.target_ratios:
        m_cap = compute_m_cap(max_in, ratio, cap_factor=cfg.cap_factor, align=64)
        cur_cap = cur_in if cur_in <= m_cap else max(
            m_cap, compute_m_cap(cur_in, ratio, cap_factor=cfg.cap_factor, align=64)
        )
        cur_in = cur_cap
        max_in = m_cap
    if max_cache_chunks is not None:
        return max(cur_in + 64, int(max_cache_chunks))
    if max_new_chunks is not None:
        needed = max(cur_in + int(max_new_chunks) + 16, 256)
        return 1 << (needed - 1).bit_length()
    return max(cur_in + 64, max_in)


def _hnet_stage_prefill_jax(
    x: jnp.ndarray,
    sp: dict,
    backbone_state: dict,
    cfg: JaxV2Config,
    stage_idx: int,
    max_in_len: int,
    alpha: jax.Array,
    valid_len: jax.Array,
    inner_cap_static: int,
):
    B, L, d_in = x.shape
    num_stages = len(cfg.target_ratios)
    target_ratio = cfg.target_ratios[stage_idx]
    m_cap = compute_m_cap(max_in_len, target_ratio, cap_factor=cfg.cap_factor, align=64)

    h = x
    enc_hists = []
    for i in range(len(sp["enc_blocks"])):
        h, hist = _local_conv_prefill_jax(h, sp["enc_blocks"][str(i)], alpha, valid_len=valid_len)
        enc_hists.append(hist)

    wq = sp["chunk_router"]["w_q"]["weight"].astype(jnp.float32)
    wk = sp["chunk_router"]["w_k"]["weight"].astype(jnp.float32)
    hf = h.astype(jnp.float32)
    q = _linear(hf, wq)
    k = _linear(hf, wk)
    q = q * jax.lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-12)
    k = k * jax.lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-12)
    p0 = jnp.ones((B, 1), dtype=jnp.float32)
    if L > 1:
        cos_sim = jnp.sum(q[:, 1:, :] * k[:, :-1, :], axis=-1)
        p_tail = 0.5 * (1.0 - cos_sim)
        p = jnp.clip(jnp.concatenate([p0, p_tail], axis=1), 0.0, 1.0)
    else:
        p = p0

    valid_mask = jnp.arange(L, dtype=jnp.int32)[None, :] < valid_len
    b = (p >= 0.5) & valid_mask
    last_pos = jnp.maximum(valid_len - 1, 0)
    prev_k = jax.lax.dynamic_slice(k, (0, last_pos, 0), (B, 1, d_in))

    # Zero-Sync Pure XLA Compaction (host senkronizasyonu yok!)
    cur_cap = L if L <= m_cap else max(m_cap, compute_m_cap(L, target_ratio, cap_factor=cfg.cap_factor, align=64))
    chunk_idx_raw = jnp.cumsum(b.astype(jnp.int32), axis=1) - 1
    valid_b = b & (chunk_idx_raw < cur_cap)
    m_t = jnp.maximum(jnp.cumsum(valid_b.astype(jnp.int32), axis=1) - 1, 0)
    M_actual = jnp.sum(valid_b.astype(jnp.int32))
    dst = jnp.where(valid_b, m_t, cur_cap)

    h_packed = jnp.zeros((B, cur_cap + 1, d_in), dtype=h.dtype).at[0, dst[0]].set(h[0])[:, :cur_cap, :]
    z_packed = _linear(h_packed, sp["enc_to_inner"]["weight"])
    p_packed = jnp.ones((B, cur_cap + 1), dtype=jnp.float32).at[0, dst[0]].set(p[0])[:, :cur_cap]
    inner_valid_mask = jnp.arange(cur_cap, dtype=jnp.int32)[None, :] < M_actual

    if stage_idx + 1 < num_stages:
        o_inner, inner_cache = _hnet_stage_prefill_jax(
            z_packed, sp["inner"], backbone_state, cfg,
            stage_idx=stage_idx + 1, max_in_len=m_cap, alpha=alpha,
            valid_len=M_actual, inner_cap_static=inner_cap_static,
        )
    else:
        o_inner, inner_cache = _backbone_prefill_jax(
            z_packed, sp["inner"], backbone_state, alpha=alpha,
            n_heads=cfg.n_heads, num_experts=cfg.num_experts, top_k=cfg.top_k,
            num_loops=cfg.num_loops, swa_window=min(int(cfg.swa_window), m_cap),
            max_cache_len=inner_cap_static, detach_moe_input=cfg.detach_moe_input,
            n_kv_heads=cfg.n_kv_heads, rope_theta=cfg.rope_theta,
            valid_len=M_actual, valid_mask=inner_valid_mask,
        )

    d_inner = o_inner.shape[-1]
    o_smooth_all = jax_causal_ema_scan(o_inner, p_packed)
    o_dec_all = _linear(o_smooth_all, sp["inner_to_dec"]["weight"])
    last_chunk = jnp.maximum(M_actual - 1, 0)
    o_smooth = jax.lax.dynamic_slice(o_smooth_all, (0, last_chunk, 0), (B, 1, d_inner)).astype(jnp.float32)
    o_up_proj = jax.lax.dynamic_slice(o_dec_all, (0, last_chunk, 0), (B, 1, d_in))

    o_up_dec = jnp.take_along_axis(o_dec_all, m_t[..., None], axis=1)
    dec_in = _linear(h, sp["enc_res"]["weight"]) + o_up_dec

    dec_h = dec_in
    dec_hists = []
    for i in range(len(sp["dec_blocks"])):
        dec_h, hist = _local_conv_prefill_jax(dec_h, sp["dec_blocks"][str(i)], alpha, valid_len=valid_len)
        dec_hists.append(hist)

    cache = {
        "enc_hists": enc_hists,
        "prev_k": prev_k,
        "o_smooth": o_smooth,
        "o_up_proj": o_up_proj,
        "dec_hists": dec_hists,
        "inner": inner_cache,
        "total_steps": valid_len.astype(jnp.int32),
        "boundary_steps": M_actual.astype(jnp.int32),
    }
    return dec_h, cache


def _hnet_stage_step_jax(
    x_step: jnp.ndarray,
    sp: dict,
    backbone_state: dict,
    cfg: JaxV2Config,
    stage_idx: int,
    max_in_len: int,
    alpha: jax.Array,
    cache: dict,
):
    num_stages = len(cfg.target_ratios)
    target_ratio = cfg.target_ratios[stage_idx]
    m_cap = compute_m_cap(max_in_len, target_ratio, cap_factor=cfg.cap_factor, align=64)

    h = x_step
    new_enc_hists = []
    for i in range(len(sp["enc_blocks"])):
        h, nh = _local_conv_step_jax(h, sp["enc_blocks"][str(i)], cache["enc_hists"][i], alpha)
        new_enc_hists.append(nh)

    wq = sp["chunk_router"]["w_q"]["weight"].astype(jnp.float32)
    wk = sp["chunk_router"]["w_k"]["weight"].astype(jnp.float32)
    hf = h.astype(jnp.float32)
    q = _linear(hf, wq)
    k = _linear(hf, wk)
    q = q * jax.lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-12)
    k = k * jax.lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-12)

    cos_sim = jnp.sum(q * cache["prev_k"], axis=-1)
    p_t = jnp.clip(0.5 * (1.0 - cos_sim), 0.0, 1.0)
    is_boundary = p_t[0, 0] >= 0.5

    def _on_boundary(op):
        h_in, p_val, o_sm_prev, _, in_cache = op
        z_in = _linear(h_in, sp["enc_to_inner"]["weight"])
        if stage_idx + 1 < num_stages:
            o_new, new_in_cache = _hnet_stage_step_jax(
                z_in, sp["inner"], backbone_state, cfg,
                stage_idx=stage_idx + 1, max_in_len=m_cap, alpha=alpha, cache=in_cache,
            )
        else:
            o_new, new_in_cache = _backbone_step_jax(
                z_in, sp["inner"], backbone_state, in_cache,
                alpha=alpha, n_heads=cfg.n_heads, top_k=cfg.top_k,
                num_loops=cfg.num_loops, swa_window=min(int(cfg.swa_window), m_cap),
                n_kv_heads=cfg.n_kv_heads, rope_theta=cfg.rope_theta,
            )
        w_p = p_val[..., None]
        new_o_sm = w_p * o_new.astype(jnp.float32) + (1.0 - w_p) * o_sm_prev
        new_o_up = _linear(new_o_sm.astype(h_in.dtype), sp["inner_to_dec"]["weight"])
        return new_o_sm, new_o_up, new_in_cache

    def _on_skip(op):
        _, _, o_sm_prev, o_up_prev, in_cache = op
        return o_sm_prev, o_up_prev, in_cache

    new_o_smooth, new_o_up_proj, new_inner_cache = jax.lax.cond(
        is_boundary,
        _on_boundary,
        _on_skip,
        (h, p_t, cache["o_smooth"], cache["o_up_proj"], cache["inner"]),
    )

    dec_in = _linear(h, sp["enc_res"]["weight"]) + new_o_up_proj
    dec_h = dec_in
    new_dec_hists = []
    for i in range(len(sp["dec_blocks"])):
        dec_h, nh = _local_conv_step_jax(dec_h, sp["dec_blocks"][str(i)], cache["dec_hists"][i], alpha)
        new_dec_hists.append(nh)

    new_cache = {
        "enc_hists": new_enc_hists,
        "prev_k": k,
        "o_smooth": new_o_smooth,
        "o_up_proj": new_o_up_proj,
        "dec_hists": new_dec_hists,
        "inner": new_inner_cache,
        "total_steps": cache["total_steps"] + jnp.asarray(1, dtype=jnp.int32),
        "boundary_steps": cache["boundary_steps"] + is_boundary.astype(jnp.int32),
    }
    return dec_h, new_cache


def prefill_v2_jax(
    params: dict,
    state: dict,
    cfg: JaxV2Config,
    idx: jnp.ndarray,
    alpha: jax.Array = 0.0,
    max_cache_chunks: int = None,
    max_new_chunks: int = None,
    fp4_qad: bool = False,
):
    """TAI-SLM v2 sifir-sync @jax.jit olay-gudumlu akiskan prefill (B=1): paralel apply_v2 ile esdegerdir."""
    assert idx.ndim == 2 and idx.shape[0] == 1 and idx.shape[1] >= 1
    eff_params = bake_fp4_params_jax(params) if fp4_qad else params
    L = int(idx.shape[1])
    L_pad = 1 << max(6, (L - 1).bit_length())
    idx_in = idx if L == L_pad else jnp.concatenate(
        [idx, jnp.zeros((1, L_pad - L), dtype=idx.dtype)], axis=1
    )
    inner_cap_static = _compute_prefill_inner_cap(
        cfg, L_pad, max_cache_chunks=max_cache_chunks, max_new_chunks=max_new_chunks
    )
    cfg_key = tuple(sorted(
        (k, tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in cfg.to_dict().items()
    ))
    pkey = (cfg_key, L_pad, inner_cap_static)
    pfn = _JAX_PREFILL_CACHE.get(pkey)
    if pfn is None:
        cfg_static = cfg
        icap_static = inner_cap_static

        @jax.jit
        def _prefill_jit(p, s, i_pad, v_len_arr, a_arr):
            h = p["byte_emb"]["weight"][i_pad]
            dec_h, sc = _hnet_stage_prefill_jax(
                h, p["stage"], s["backbone"], cfg_static,
                stage_idx=0, max_in_len=cfg_static.seq_len, alpha=a_arr,
                valid_len=v_len_arr, inner_cap_static=icap_static,
            )
            dec_norm = rms_norm(dec_h, p["out_norm"]["weight"])
            logits = _linear(dec_norm, p["lm_head"]["weight"])
            return logits, sc

        if len(_JAX_PREFILL_CACHE) >= 8:
            oldest = next(iter(_JAX_PREFILL_CACHE))
            del _JAX_PREFILL_CACHE[oldest]
        _JAX_PREFILL_CACHE[pkey] = _prefill_jit
        pfn = _prefill_jit

    logits_pad, stage_cache = pfn(
        eff_params,
        state,
        idx_in,
        jnp.asarray(L, dtype=jnp.int32),
        jnp.asarray(alpha, dtype=jnp.float32),
    )
    return logits_pad[:, :L, :], stage_cache


def decode_step_v2_jax(
    params: dict,
    state: dict,
    cfg: JaxV2Config,
    next_idx: jnp.ndarray,
    cache: dict,
    alpha: jax.Array = 0.0,
):
    """TAI-SLM v2 tek-byte akışkan adım (@jax.jit): b_t == 0 iken GlobalBackbone jax.lax.cond ile atlanır."""
    assert next_idx.ndim == 2 and next_idx.shape == (1, 1)
    alpha_arr = jnp.asarray(alpha, dtype=jnp.float32)
    h = params["byte_emb"]["weight"][next_idx]
    backbone_state = state["backbone"]
    dec_h, new_cache = _hnet_stage_step_jax(
        h, params["stage"], backbone_state, cfg,
        stage_idx=0, max_in_len=cfg.seq_len, alpha=alpha_arr, cache=cache,
    )
    dec_norm = rms_norm(dec_h, params["out_norm"]["weight"])
    logits = _linear(dec_norm, params["lm_head"]["weight"])
    return logits, new_cache


_JAX_GEN_SCAN_CACHE = {}


def _sample_next_jax(next_logits: jnp.ndarray, key: jax.Array, temperature, top_k: int):
    if top_k == 1:
        return jnp.argmax(next_logits, axis=-1, keepdims=True)
    temp_f = jnp.maximum(jnp.asarray(temperature, dtype=jnp.float32), 1e-6)
    if top_k is not None and top_k < next_logits.shape[-1]:
        top_vals, top_idx = jax.lax.top_k(next_logits, top_k)
        scaled_k = top_vals.astype(jnp.float32) / temp_f
        pick = jax.random.categorical(key, scaled_k, axis=-1)[:, None]
        return jnp.take_along_axis(top_idx, pick, axis=-1)
    scaled = next_logits.astype(jnp.float32) / temp_f
    return jax.random.categorical(key, scaled, axis=-1)[:, None]


def generate_jax(
    version: str,
    params: dict,
    state: dict,
    cfg,
    idx: jnp.ndarray,
    key: jax.Array,
    max_new_bytes: int = 300,
    temperature: float = 0.8,
    top_k: int = 25,
    use_cache: bool = True,
    fp4_qad: bool = False,
) -> jnp.ndarray:
    """v1.1 veya v2 ile autoregressive byte üretimi (v2 varsayılan use_cache=True)."""
    if max_new_bytes <= 0:
        return idx

    if fp4_qad:
        params = bake_fp4_params_jax(params)

    ver = str(version).lower().strip()
    is_v2 = ver in ("v2", "v2.0", "2")
    alpha_zero = jnp.asarray(0.0, dtype=jnp.float32)

    if is_v2 and use_cache and idx.shape[0] == 1:
        cur = idx[:, -cfg.seq_len:]
        logits, cache = prefill_v2_jax(
            params, state, cfg, cur, alpha=alpha_zero, max_new_chunks=max_new_bytes, fp4_qad=False
        )

        key, sk = jax.random.split(key)
        next_b = _sample_next_jax(logits[:, -1, :], sk, temperature, top_k).astype(idx.dtype)
        if max_new_bytes == 1:
            return jnp.concatenate([idx, next_b], axis=1)

        n_steps = max_new_bytes - 1
        out_cap = 1 << max(6, (n_steps - 1).bit_length())
        top_k_key = int(top_k) if (top_k is not None and top_k < cfg.vocab_size) else 0
        cfg_key = tuple(sorted(
            (k, tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in cfg.to_dict().items()
        ))
        c_ptr = cache["inner"]
        while isinstance(c_ptr, dict) and "inner" in c_ptr:
            c_ptr = c_ptr["inner"]
        inner_cap = int(c_ptr["prelude"]["k"].shape[1])
        scan_key = (cfg_key, inner_cap, out_cap, top_k_key)
        scan_fn = _JAX_GEN_SCAN_CACHE.get(scan_key)
        if scan_fn is None:
            tk_arg = top_k_key if top_k_key > 0 else None
            cfg_static = cfg
            out_cap_static = out_cap

            @jax.jit
            def _fori_decode(p, s, tok0, init_c, rng_key, n_steps_arr, temp_arr):
                out_buf = jnp.zeros((1, out_cap_static), dtype=tok0.dtype)

                def _body(i, carry):
                    tok_cur, c_cur, k_cur, buf = carry
                    k_next, subkey = jax.random.split(k_cur)
                    step_lg, new_c = decode_step_v2_jax(p, s, cfg_static, tok_cur, c_cur, alpha=alpha_zero)
                    nxt = _sample_next_jax(step_lg[:, -1, :], subkey, temp_arr, tk_arg).astype(tok_cur.dtype)
                    buf = buf.at[:, i].set(nxt[:, 0])
                    return (nxt, new_c, k_next, buf)

                _, _, _, buf = jax.lax.fori_loop(0, n_steps_arr, _body, (tok0, init_c, rng_key, out_buf))
                return buf

            if len(_JAX_GEN_SCAN_CACHE) >= 8:
                oldest = next(iter(_JAX_GEN_SCAN_CACHE))
                del _JAX_GEN_SCAN_CACHE[oldest]
            _JAX_GEN_SCAN_CACHE[scan_key] = _fori_decode
            scan_fn = _fori_decode

        n_steps_arr = jnp.asarray(n_steps, dtype=jnp.int32)
        temp_arr = jnp.asarray(max(float(temperature), 1e-6), dtype=jnp.float32)
        buf = scan_fn(params, state, next_b, cache, key, n_steps_arr, temp_arr)
        gen_tail = buf[:, :n_steps]
        return jnp.concatenate([idx, next_b, gen_tail], axis=1)

    @jax.jit
    def _step_logits(p, s, cur):
        logits, _, _, _ = apply_jax_model(ver, p, s, cfg, cur, targets=None, alpha=alpha_zero, use_mtp=False)
        return logits[:, -1, :].astype(jnp.float32)

    out = idx
    for step_i in range(max_new_bytes):
        cur = out[:, -cfg.seq_len:]
        cur_len = cur.shape[1]
        if not is_v2:
            rem = cur_len % cfg.patch_size
            if rem != 0:
                pad = jnp.zeros((cur.shape[0], cfg.patch_size - rem), dtype=cur.dtype)
                cur_in = jnp.concatenate([cur, pad], axis=1)
                logits_all, _, _, _ = apply_v1(params, state, cfg, cur_in, targets=None, alpha=alpha_zero, use_mtp=False)
                next_logits = logits_all[:, cur_len - 1, :].astype(jnp.float32)
            else:
                next_logits = _step_logits(params, state, cur)
        else:
            next_logits = _step_logits(params, state, cur)

        key, sk = jax.random.split(key)
        next_b = _sample_next_jax(next_logits, sk, temperature, top_k)
        out = jnp.concatenate([out, next_b.astype(out.dtype)], axis=1)
    return out
