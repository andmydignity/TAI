import math
from dataclasses import dataclass, asdict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_ckpt
from .kernels import (
    triton_causal_ema_scan,
    triton_cosine_boundary_prob,
    chunked_linear_cross_entropy,
    detect_torch_fp8_mode,
)
from .model import (
    RMSNorm,
    QADLinear,
    FoldableFFN,
    GatedShortConvLayer,
    GlobalSandwichBlock,
    LoopedCoreBlock,
    HierarchicalLoopedMoE,
)


def compute_m_cap(seq_len: int, target_ratio: float, cap_factor: float = 1.5, align: int = 64) -> int:
    """CUDA Graph ve TPU MXU dostu statik chunk tavan kapasitesi (64/128 hizalı)."""
    raw = math.ceil((seq_len / float(target_ratio)) * float(cap_factor))
    aligned = ((raw + align - 1) // align) * align
    return max(1, min(seq_len, aligned))


@dataclass
class TAISLMv2Config:
    """TAI-SLM v2 mimari yapılandırması (H-Net Dynamic Chunking + 2-Tur Looped MoE + Plain 2L-FFN + Pre-Norm + Byte/Chunk-MTP)."""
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
    mtp_depth: int = 3  # t+1 (main), t+2, t+3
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
            self.target_ratios = tuple(float(p) for p in parts)
        else:
            self.target_ratios = tuple(float(r) for r in self.target_ratios)
        assert len(self.target_ratios) >= 1, "target_ratios en az 1 kademe içermeli"
        assert all(r > 1.0 for r in self.target_ratios), f"target_ratios > 1.0 olmalı: {self.target_ratios}"
        if self.n_kv_heads is not None:
            self.n_kv_heads = int(self.n_kv_heads)
            assert self.n_kv_heads >= 1 and self.n_heads % self.n_kv_heads == 0, (
                f"n_heads ({self.n_heads}) n_kv_heads ({self.n_kv_heads}) ile tam bölünmeli"
            )
        self.rope_theta = float(self.rope_theta)
        self.swa_window = int(self.swa_window)
        self.num_core_layers = int(self.num_core_layers)
        self.num_global_layers = int(self.num_global_layers)
        assert self.swa_window >= 1, "swa_window >= 1 olmalı"
        assert self.num_core_layers >= 1, "num_core_layers >= 1 olmalı"
        assert self.num_global_layers >= 2 and self.num_global_layers % 2 == 0, (
            "num_global_layers >= 2 ve çift sayı olmalı"
        )
        if self.eos_id is not None:
            self.eos_id = int(self.eos_id)
            if self.eos_id < 0:
                self.eos_id = None
            else:
                assert 0 <= self.eos_id < self.vocab_size, f"eos_id [0, {self.vocab_size}) aralığında olmalı"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["target_ratios"] = list(self.target_ratios)
        return d


class LocalConvBlock(nn.Module):
    """Sıfır yerel KV-Cache ile causal GatedShortConv (k=7) + Plain 2L-FFN (opsiyonel 3->2 Fold)."""
    def __init__(self, d_model: int, kernel_size: int = 7, foldable_ffn: bool = False):
        super().__init__()
        self.n1 = RMSNorm(d_model)
        self.conv = GatedShortConvLayer(d_model, kernel_size=kernel_size)
        self.n2 = RMSNorm(d_model)
        self.ffn = FoldableFFN(d_model, d_model * 2, foldable=foldable_ffn)

    def forward(self, x: torch.Tensor, doc_id: torch.Tensor = None) -> torch.Tensor:
        x = x + self.conv(self.n1(x), doc_id=doc_id)
        x = x + self.ffn(self.n2(x))
        return x

    @torch.no_grad()
    def prefill_with_state(self, x: torch.Tensor):
        c, hist = self.conv.prefill_with_state(self.n1(x))
        x = x + c
        x = x + self.ffn(self.n2(x))
        return x, hist

    @torch.no_grad()
    def step_with_state(self, x: torch.Tensor, hist: torch.Tensor):
        c, hist = self.conv.step_with_state(self.n1(x), hist)
        x = x + c
        x = x + self.ffn(self.n2(x))
        return x, hist

    @torch.no_grad()
    def step_with_state_inplace(self, x: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        c = self.conv.step_with_state_inplace(self.n1(x), hist)
        x = x + c
        return x + self.ffn(self.n2(x))


class ChunkRouter(nn.Module):
    """
    H-Net Dynamic Chunking Sınır Yönlendiricisi (BF16/FP32 kilitli — FP4 QAD dışı!):
      q_t = W_q h_t, k_t = W_k h_t
      p_t = 0.5 * (1 - cos(q_t, k_{t-1})), p_0 = 1.0
      b_t = 1{p_t >= 0.5}
    """
    def __init__(self, d_model: int):
        super().__init__()
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        nn.init.eye_(self.w_q.weight)
        nn.init.eye_(self.w_k.weight)

    def forward(self, h: torch.Tensor):
        p = triton_cosine_boundary_prob(self.w_q(h), self.w_k(h), eps=1e-6)
        b = p >= 0.5
        return p, b


class GlobalBackbone(nn.Module):
    """v2 Global Omurga (Pre-Norm + Plain 2L-FFN): Prelude (G/2 KV) -> Looped MoE Core(s) (1xShortConv + SWA, 0 Global KV) -> Postlude (G/2 KV)."""
    def __init__(
        self,
        d_global: int,
        n_heads: int,
        d_expert: int,
        num_experts: int,
        top_k: int,
        num_loops: int,
        max_chunks: int,
        use_second_conv: bool = False,
        use_cross_pass_gate: bool = False,
        detach_moe_input: bool = False,
        use_post_norm: bool = False,
        foldable_ffn: bool = False,
        n_kv_heads: int = None,
        use_qk_norm: bool = False,
        rope_theta: float = 10000.0,
        swa_window: int = 32,
        num_core_layers: int = 1,
        num_global_layers: int = 2,
        grad_checkpoint: bool = False,
    ):
        super().__init__()
        self.d_global = d_global
        self.num_loops = num_loops
        self.grad_checkpoint = bool(grad_checkpoint)
        n_pre = max(1, int(num_global_layers) // 2)
        n_post = max(1, int(num_global_layers) - n_pre)
        swa_w = min(int(swa_window), max_chunks)

        def _make_global():
            return GlobalSandwichBlock(
                d_global, n_heads, d_ff=d_expert, max_seq=max_chunks,
                use_post_norm=use_post_norm, foldable_ffn=foldable_ffn,
                n_kv_heads=n_kv_heads, use_qk_norm=use_qk_norm, rope_theta=rope_theta,
            )

        def _make_core():
            return LoopedCoreBlock(
                d_model=d_global,
                n_heads=n_heads,
                d_expert=d_expert,
                num_experts=num_experts,
                top_k=top_k,
                max_patches=max_chunks,
                swa_window=swa_w,
                use_second_conv=use_second_conv,
                use_cross_pass_gate=use_cross_pass_gate,
                detach_moe_input=detach_moe_input,
                use_post_norm=use_post_norm,
                foldable_ffn=foldable_ffn,
                n_kv_heads=n_kv_heads,
                use_qk_norm=use_qk_norm,
                rope_theta=rope_theta,
            )

        self.prelude = _make_global()
        self.extra_preludes = nn.ModuleList([_make_global() for _ in range(n_pre - 1)])
        self.step_emb = nn.Embedding(num_loops, d_global)
        self.core = _make_core()
        self.extra_cores = nn.ModuleList([_make_core() for _ in range(max(0, int(num_core_layers) - 1))])
        self.postlude = _make_global()
        self.extra_postludes = nn.ModuleList([_make_global() for _ in range(n_post - 1)])
        self.global_out_norm = RMSNorm(d_global)

    @property
    def all_preludes(self):
        return [self.prelude, *self.extra_preludes]

    @property
    def all_cores(self):
        return [self.core, *self.extra_cores]

    @property
    def all_postludes(self):
        return [self.postlude, *self.extra_postludes]

    def forward(
        self,
        z: torch.Tensor,
        valid_mask: torch.Tensor = None,
        return_loop_probs: bool = False,
        doc_id: torch.Tensor = None,
    ):
        use_ckpt = self.grad_checkpoint and self.training and torch.is_grad_enabled()
        global_mask = None
        swa_mask = None
        if doc_id is not None:
            S = z.size(1)
            pos = torch.arange(S, device=z.device)
            causal = pos[:, None] >= pos[None, :]
            same_doc = doc_id[:, :, None] == doc_id[:, None, :]
            global_mask = (causal.unsqueeze(0) & same_doc).unsqueeze(1)
            swa_w = self.core.swa.window_size
            if swa_w is not None and swa_w < S:
                swa_win = (pos[:, None] - pos[None, :]) < swa_w
                swa_mask = (causal.unsqueeze(0) & swa_win.unsqueeze(0) & same_doc).unsqueeze(1)
            else:
                swa_mask = global_mask

        g = z
        for blk in self.all_preludes:
            g = torch_ckpt(blk, g, global_mask, use_reentrant=False) if use_ckpt else blk(g, attn_mask=global_mask)

        cores = self.all_cores
        prev_states = [None] * len(cores)
        prev_probs_list = [None] * len(cores)
        loop_probs = []
        for t in range(self.num_loops):
            s_emb = self.step_emb.weight[t].view(1, 1, self.d_global)
            for c_idx, core_blk in enumerate(cores):
                g_in = g
                if use_ckpt:
                    g, cur_probs = torch_ckpt(
                        core_blk, g, s_emb, prev_states[c_idx], prev_probs_list[c_idx], valid_mask, doc_id, swa_mask,
                        use_reentrant=False,
                    )
                else:
                    g, cur_probs = core_blk(
                        g, s_emb, prev_state=prev_states[c_idx], prev_probs=prev_probs_list[c_idx],
                        valid_mask=valid_mask, doc_id=doc_id, attn_mask=swa_mask,
                    )
                prev_states[c_idx] = g_in
                prev_probs_list[c_idx] = cur_probs
                if return_loop_probs and c_idx == 0:
                    if valid_mask is not None:
                        vm = valid_mask.float().unsqueeze(-1)
                        mean_p = (cur_probs * vm).sum(dim=(0, 1)) / vm.sum().clamp(min=1.0)
                    else:
                        mean_p = cur_probs.mean(dim=(0, 1))
                    loop_probs.append(mean_p.cpu())

        for blk in self.all_postludes:
            g = torch_ckpt(blk, g, global_mask, use_reentrant=False) if use_ckpt else blk(g, attn_mask=global_mask)
        g = self.global_out_norm(g)
        zero_ratio = z.new_zeros((), dtype=torch.float32)
        return g, zero_ratio, loop_probs

    @torch.no_grad()
    def prefill_stream(self, z: torch.Tensor, max_cache_len: int = None):
        g, pre_kv = self.prelude.prefill_with_cache(z, max_cache_len=max_cache_len)
        shared_rope = (pre_kv["rope_cos"], pre_kv["rope_sin"])
        extra_pre_kvs = []
        for blk in self.extra_preludes:
            g, ekv = blk.prefill_with_cache(g, max_cache_len=max_cache_len, shared_rope=shared_rope)
            extra_pre_kvs.append(ekv)

        cores = self.all_cores
        n_cores = len(cores)
        prev_states = [None] * n_cores
        prev_probs_list = [None] * n_cores
        loop_caches = []
        for t in range(self.num_loops):
            s_emb = self.step_emb.weight[t].view(1, 1, self.d_global)
            for c_idx, core_blk in enumerate(cores):
                g_in = g
                g, cur_probs, l_cache = core_blk.prefill_with_cache(
                    g, s_emb, prev_state=prev_states[c_idx], prev_probs=prev_probs_list[c_idx],
                    shared_rope=shared_rope,
                )
                loop_caches.append(l_cache)
                prev_states[c_idx] = g_in
                prev_probs_list[c_idx] = cur_probs

        g, post_kv = self.postlude.prefill_with_cache(g, max_cache_len=max_cache_len, shared_rope=shared_rope)
        extra_post_kvs = []
        for blk in self.extra_postludes:
            g, ekv = blk.prefill_with_cache(g, max_cache_len=max_cache_len, shared_rope=shared_rope)
            extra_post_kvs.append(ekv)
        g = self.global_out_norm(g)
        cache = {"prelude": pre_kv, "loops": loop_caches, "postlude": post_kv}
        if extra_pre_kvs:
            cache["extra_preludes"] = extra_pre_kvs
        if extra_post_kvs:
            cache["extra_postludes"] = extra_post_kvs
        return g, cache

    @torch.no_grad()
    def step_stream(self, z_step: torch.Tensor, cache: dict) -> torch.Tensor:
        g = self.prelude.step_with_cache(z_step, cache["prelude"])
        for i, blk in enumerate(self.extra_preludes):
            g = blk.step_with_cache(g, cache["extra_preludes"][i])

        cores = self.all_cores
        n_cores = len(cores)
        prev_states = [None] * n_cores
        prev_probs_list = [None] * n_cores
        for t in range(self.num_loops):
            s_emb = self.step_emb.weight[t].view(1, 1, self.d_global)
            for c_idx, core_blk in enumerate(cores):
                g_in = g
                l_idx = t * n_cores + c_idx
                g, cur_probs = core_blk.step_with_cache(
                    g, s_emb, cache["loops"][l_idx], prev_state=prev_states[c_idx], prev_probs=prev_probs_list[c_idx]
                )
                prev_states[c_idx] = g_in
                prev_probs_list[c_idx] = cur_probs

        g = self.postlude.step_with_cache(g, cache["postlude"])
        for i, blk in enumerate(self.extra_postludes):
            g = blk.step_with_cache(g, cache["extra_postludes"][i])
        return self.global_out_norm(g)

    @torch.no_grad()
    def step_stream_static(self, z_step: torch.Tensor, cache: dict) -> torch.Tensor:
        """CUDA Graph uyumlu sıfır host-sync sabit-şekilli global adım."""
        g = self.prelude.step_with_cache_static(z_step, cache["prelude"])
        for i, blk in enumerate(self.extra_preludes):
            g = blk.step_with_cache_static(g, cache["extra_preludes"][i])

        cores = self.all_cores
        n_cores = len(cores)
        prev_states = [None] * n_cores
        prev_probs_list = [None] * n_cores
        for t in range(self.num_loops):
            s_emb = self.step_emb.weight[t].view(1, 1, self.d_global)
            for c_idx, core_blk in enumerate(cores):
                g_in = g
                l_idx = t * n_cores + c_idx
                g, cur_probs = core_blk.step_with_cache_static(
                    g, s_emb, cache["loops"][l_idx], prev_state=prev_states[c_idx], prev_probs=prev_probs_list[c_idx]
                )
                prev_states[c_idx] = g_in
                prev_probs_list[c_idx] = cur_probs

        g = self.postlude.step_with_cache_static(g, cache["postlude"])
        for i, blk in enumerate(self.extra_postludes):
            g = blk.step_with_cache_static(g, cache["extra_postludes"][i])
        return self.global_out_norm(g)


class HNetStage(nn.Module):
    """
    Rekürsif H-Net Dinamik Parçalama Kademesi:
      Encoder Conv -> ChunkRouter -> Zero-Sync Bounded Compaction (sağdan pad) -> Inner
      -> triton_causal_ema_scan -> Zero-Sync Gather + STE Upsampling -> Decoder Conv
    """
    def __init__(
        self,
        d_in: int,
        d_inner: int,
        max_in_len: int,
        target_ratio: float,
        cap_factor: float,
        local_layers: int,
        inner_module: nn.Module,
        foldable_ffn: bool = False,
        grad_checkpoint: bool = False,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_inner = d_inner
        self.max_in_len = max_in_len
        self.target_ratio = float(target_ratio)
        self.grad_checkpoint = bool(grad_checkpoint)
        self.m_cap = compute_m_cap(max_in_len, target_ratio, cap_factor=cap_factor, align=64)

        self.enc_blocks = nn.ModuleList([LocalConvBlock(d_in, kernel_size=7, foldable_ffn=foldable_ffn) for _ in range(local_layers)])
        self.chunk_router = ChunkRouter(d_in)
        self.enc_to_inner = QADLinear(d_in, d_inner, bias=False)

        self.inner = inner_module

        self.inner_to_dec = QADLinear(d_inner, d_in, bias=False)
        self.enc_res = QADLinear(d_in, d_in, bias=False)
        self.dec_blocks = nn.ModuleList([LocalConvBlock(d_in, kernel_size=7, foldable_ffn=foldable_ffn) for _ in range(local_layers)])

        # CUDA-Graph-safe FP32 tanı buffer'ları (senkron sadece log anında)
        self.register_buffer("last_boundary_rate", torch.tensor(1.0 / self.target_ratio, dtype=torch.float32), persistent=False)
        self.register_buffer("last_overflow_rate", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("last_ratio_loss", torch.zeros((), dtype=torch.float32), persistent=False)

    def _apply(self, fn):
        super()._apply(fn)
        self.last_boundary_rate = self.last_boundary_rate.float()
        self.last_overflow_rate = self.last_overflow_rate.float()
        self.last_ratio_loss = self.last_ratio_loss.float()
        return self

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor = None,
        return_loop_probs: bool = False,
        return_chunk_info: bool = False,
        doc_id: torch.Tensor = None,
    ):
        B, L, _ = x.shape
        use_ckpt = self.grad_checkpoint and self.training and torch.is_grad_enabled()

        # 1) Lokal nedensel konvolüsyon kodlayıcı
        h = x
        for blk in self.enc_blocks:
            h = torch_ckpt(blk, h, doc_id, use_reentrant=False) if use_ckpt else blk(h, doc_id=doc_id)

        # 2) Kosinüs sınır tahmini + EOS doküman başı zorunlu sınır (p=1.0 -> Causal EMA %100 sıfırlanır)
        p, b = self.chunk_router(h)
        if doc_id is not None:
            doc_start = torch.ones((B, L), device=h.device, dtype=torch.bool)
            if L > 1:
                doc_start[:, 1:] = doc_id[:, 1:] != doc_id[:, :-1]
            if valid_mask is not None:
                doc_start = doc_start & valid_mask
            p = torch.where(doc_start, torch.ones_like(p), p)
            b = b | doc_start
        if valid_mask is not None:
            b = b & valid_mask

        # 3) Zero-sync sağ-pad'li bounded paketleme (cur_cap <= self.m_cap sabit garantili)
        cur_cap = self.m_cap if (L == self.max_in_len or L > self.m_cap) else L
        chunk_idx_raw = torch.cumsum(b.to(torch.int64), dim=1) - 1
        valid_b = b & (chunk_idx_raw < cur_cap)
        m_t = torch.cumsum(valid_b.to(torch.int64), dim=1) - 1
        M_b = valid_b.to(torch.int64).sum(dim=1)

        # bias=False gereği scatter sonrası enc_to_inner ve gather öncesi inner_to_dec matematiksel olarak özdeştir (2.67x az FLOP!)
        dst = torch.where(valid_b, m_t, cur_cap)
        h_buf = h.new_zeros((B, cur_cap + 1, self.d_in))
        h_buf = h_buf.scatter(1, dst.unsqueeze(-1).expand(-1, -1, self.d_in), h)
        z_packed = self.enc_to_inner(h_buf[:, :cur_cap, :])

        p_buf = torch.ones((B, cur_cap + 1), device=h.device, dtype=torch.float32)
        p_buf = p_buf.scatter(1, dst, p)
        p_packed = p_buf[:, :cur_cap]

        inner_valid_mask = torch.arange(cur_cap, device=h.device, dtype=torch.int64).unsqueeze(0) < M_b.unsqueeze(1)
        if doc_id is not None:
            doc_buf = torch.zeros((B, cur_cap + 1), device=h.device, dtype=torch.int32)
            doc_buf = doc_buf.scatter(1, dst, doc_id.to(torch.int32))
            inner_doc_id = doc_buf[:, :cur_cap]
        else:
            inner_doc_id = None

        # 4) İç kademe veya Global Backbone
        o_inner, inner_ratio_loss, loop_probs = self.inner(
            z_packed, valid_mask=inner_valid_mask, return_loop_probs=return_loop_probs, doc_id=inner_doc_id
        )

        # 5) Causal EMA Smoothing Scan + gather öncesi projeksiyon + Zero-Sync Gather + STE Upsampling
        o_smooth = triton_causal_ema_scan(o_inner, p_packed)
        o_dec_chunks = self.inner_to_dec(o_smooth)
        gather_idx = m_t.unsqueeze(-1).expand(-1, -1, self.d_in)
        o_up_dec = torch.gather(o_dec_chunks, 1, gather_idx)

        c_t = torch.where(valid_b, p, 1.0 - p)
        ste_c = (c_t + (1.0 - c_t).detach()).to(h.dtype).unsqueeze(-1)
        dec_in = self.enc_res(h) + ste_c * o_up_dec

        # 6) Lokal nedensel konvolüsyon çözücü
        dec_h = dec_in
        for blk in self.dec_blocks:
            dec_h = torch_ckpt(blk, dec_h, doc_id, use_reentrant=False) if use_ckpt else blk(dec_h, doc_id=doc_id)

        # 7) H-Net ratio_loss (gerçek sınır oranı F vs yumuşak olasılık G)
        N = self.target_ratio
        if valid_mask is not None:
            vm_f = valid_mask.float()
            denom = vm_f.sum().clamp(min=1.0)
            F_rate = (b.float() * vm_f).sum() / denom
            G_rate = (p * vm_f).sum() / denom
            dropped = (b & (~valid_b)).float() * vm_f
            b_sum = (b.float() * vm_f).sum().clamp(min=1.0)
        else:
            F_rate = b.float().mean()
            G_rate = p.mean()
            dropped = (b & (~valid_b)).float()
            b_sum = b.float().sum().clamp(min=1.0)

        stage_ratio_loss = (N / (N - 1.0)) * ((N - 1.0) * F_rate * G_rate + (1.0 - F_rate) * (1.0 - G_rate))
        if self.training:
            with torch.no_grad():
                self.last_boundary_rate.copy_(F_rate.detach())
                self.last_overflow_rate.copy_((dropped.sum() / b_sum).detach())
                self.last_ratio_loss.copy_(stage_ratio_loss.detach())

        if return_chunk_info:
            return dec_h, stage_ratio_loss + inner_ratio_loss, loop_probs, (o_inner, dst, cur_cap)
        return dec_h, stage_ratio_loss + inner_ratio_loss, loop_probs

    @torch.no_grad()
    def prefill_stream(self, x: torch.Tensor, max_cache_len: int = None, max_new_chunks: int = None):
        B, L, _ = x.shape
        assert B == 1 and L >= 1

        h = x
        enc_hists = []
        for blk in self.enc_blocks:
            h, hist = blk.prefill_with_state(h)
            enc_hists.append(hist)

        q = F.normalize(self.chunk_router.w_q(h).float(), dim=-1, eps=1e-6)
        k = F.normalize(self.chunk_router.w_k(h).float(), dim=-1, eps=1e-6)
        p0 = torch.ones((B, 1), device=h.device, dtype=torch.float32)
        if L > 1:
            cos_sim = (q[:, 1:, :] * k[:, :-1, :]).sum(dim=-1)
            p_tail = 0.5 * (1.0 - cos_sim)
            p = torch.cat([p0, p_tail], dim=1).clamp(0.0, 1.0)
        else:
            p = p0
        b = p >= 0.5
        prev_k = k[:, -1:, :]

        b_mask = b[0]
        z_sel = self.enc_to_inner(h[:, b_mask, :])
        p_sel = p[:, b_mask]
        if max_cache_len is not None:
            inner_cap = max_cache_len
        elif isinstance(self.inner, HNetStage):
            inner_cap = None
        elif max_new_chunks is not None:
            needed = z_sel.size(1) + int(max_new_chunks) + 16
            inner_cap = 1024
            while inner_cap < needed:
                inner_cap *= 2
        else:
            inner_cap = self.m_cap

        if isinstance(self.inner, HNetStage):
            o_inner, inner_cache = self.inner.prefill_stream(
                z_sel, max_cache_len=inner_cap, max_new_chunks=max_new_chunks
            )
        else:
            o_inner, inner_cache = self.inner.prefill_stream(z_sel, max_cache_len=inner_cap)
        o_smooth_all = triton_causal_ema_scan(o_inner, p_sel)
        o_dec_all = self.inner_to_dec(o_smooth_all)
        o_smooth = o_smooth_all[:, -1:, :].float()
        o_up_proj = o_dec_all[:, -1:, :].contiguous()

        m_t = torch.cumsum(b.to(torch.int64), dim=1) - 1
        dec_in = self.enc_res(h) + o_dec_all[:, m_t[0], :]

        dec_h = dec_in
        dec_hists = []
        for blk in self.dec_blocks:
            dec_h, hist = blk.prefill_with_state(dec_h)
            dec_hists.append(hist)

        cache = {
            "enc_hists": enc_hists,
            "prev_k": prev_k,
            "o_smooth": o_smooth,
            "o_up_proj": o_up_proj,
            "dec_hists": dec_hists,
            "inner": inner_cache,
            "total_steps": L,
            "boundary_steps": int(b_mask.sum().item()),
        }
        return dec_h, cache

    @torch.no_grad()
    def step_stream(self, x_step: torch.Tensor, cache: dict) -> torch.Tensor:
        h = x_step
        enc_hists = cache["enc_hists"]
        for i, blk in enumerate(self.enc_blocks):
            h, enc_hists[i] = blk.step_with_state(h, enc_hists[i])

        q = F.normalize(self.chunk_router.w_q(h).float(), dim=-1, eps=1e-6)
        k = F.normalize(self.chunk_router.w_k(h).float(), dim=-1, eps=1e-6)
        cos_sim = (q * cache["prev_k"]).sum(dim=-1)
        p_t = (0.5 * (1.0 - cos_sim)).clamp(0.0, 1.0)
        is_boundary = bool((p_t >= 0.5).item())
        cache["prev_k"] = k
        cache["total_steps"] += 1

        if is_boundary:
            cache["boundary_steps"] += 1
            o_new = self.inner.step_stream(self.enc_to_inner(h), cache["inner"])
            w_p = p_t.unsqueeze(-1)
            cache["o_smooth"] = w_p * o_new.float() + (1.0 - w_p) * cache["o_smooth"]
            cache["o_up_proj"] = self.inner_to_dec(cache["o_smooth"].to(h.dtype))

        dec_in = self.enc_res(h) + cache["o_up_proj"]
        dec_h = dec_in
        dec_hists = cache["dec_hists"]
        for i, blk in enumerate(self.dec_blocks):
            dec_h, dec_hists[i] = blk.step_with_state(dec_h, dec_hists[i])
        return dec_h


class TAISLMv2(nn.Module):
    """TAI-SLM v2: Rekürsif H-Net Dynamic Chunking + 2-Tur Looped Sparse MoE + Plain 2L-FFN + Pre-Norm + Byte/Chunk-MTP."""
    def __init__(
        self,
        config: TAISLMv2Config = None,
        *,
        vocab_size: int = None,
        seq_len: int = None,
        target_ratios=None,
        cap_factor: float = None,
        ratio_loss_weight: float = None,
        d_local: int = None,
        d_global: int = None,
        n_heads: int = None,
        n_kv_heads: int = None,
        d_expert: int = None,
        num_experts: int = None,
        top_k: int = None,
        num_loops: int = None,
        mtp_depth: int = None,
        local_layers: int = None,
        chunk_mtp_weight: float = None,
        chunk_mtp_horizons: int = None,
        chunk_mtp_bytes: int = None,
        use_second_conv: bool = None,
        use_cross_pass_gate: bool = None,
        detach_moe_input: bool = None,
        use_post_norm: bool = None,
        use_foldable_ffn: bool = None,
        use_qk_norm: bool = None,
        rope_theta: float = None,
        swa_window: int = None,
        num_core_layers: int = None,
        num_global_layers: int = None,
        grad_checkpoint: bool = None,
    ):
        super().__init__()
        if isinstance(config, TAISLMv2Config):
            cfg_dict = config.to_dict()
        elif isinstance(config, dict):
            cfg_dict = TAISLMv2Config(**config).to_dict()
        else:
            cfg_dict = TAISLMv2Config().to_dict()

        overrides = dict(
            vocab_size=vocab_size,
            seq_len=seq_len,
            target_ratios=target_ratios,
            cap_factor=cap_factor,
            ratio_loss_weight=ratio_loss_weight,
            d_local=d_local,
            d_global=d_global,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            d_expert=d_expert,
            num_experts=num_experts,
            top_k=top_k,
            num_loops=num_loops,
            mtp_depth=mtp_depth,
            local_layers=local_layers,
            chunk_mtp_weight=chunk_mtp_weight,
            chunk_mtp_horizons=chunk_mtp_horizons,
            chunk_mtp_bytes=chunk_mtp_bytes,
            use_second_conv=use_second_conv,
            use_cross_pass_gate=use_cross_pass_gate,
            detach_moe_input=detach_moe_input,
            use_post_norm=use_post_norm,
            use_foldable_ffn=use_foldable_ffn,
            use_qk_norm=use_qk_norm,
            rope_theta=rope_theta,
            swa_window=swa_window,
            num_core_layers=num_core_layers,
            num_global_layers=num_global_layers,
            grad_checkpoint=grad_checkpoint,
        )
        for k, v in overrides.items():
            if v is not None:
                cfg_dict[k] = v

        cfg = TAISLMv2Config(**cfg_dict)
        self.config = cfg
        self.vocab_size = cfg.vocab_size
        self.seq_len = cfg.seq_len
        self.d_local = cfg.d_local
        self.d_global = cfg.d_global
        self.num_loops = cfg.num_loops
        self.mtp_depth = cfg.mtp_depth
        self.ratio_loss_weight = float(cfg.ratio_loss_weight)
        self.chunk_mtp_weight = float(cfg.chunk_mtp_weight)
        self.chunk_mtp_horizons = int(cfg.chunk_mtp_horizons)
        self.chunk_mtp_bytes = int(cfg.chunk_mtp_bytes)

        self.byte_emb = nn.Embedding(cfg.vocab_size, cfg.d_local)

        # Her kademe için girdi uzunluğunu ve m_cap'i hesapla
        ratios = cfg.target_ratios
        stage_specs = []
        cur_len = cfg.seq_len
        for idx, ratio in enumerate(ratios):
            d_in = cfg.d_local if idx == 0 else cfg.d_global
            d_inner = cfg.d_global
            stage_specs.append((d_in, d_inner, cur_len, ratio))
            cur_len = compute_m_cap(cur_len, ratio, cap_factor=cfg.cap_factor, align=64)

        self.backbone = GlobalBackbone(
            d_global=cfg.d_global,
            n_heads=cfg.n_heads,
            d_expert=cfg.d_expert,
            num_experts=cfg.num_experts,
            top_k=cfg.top_k,
            num_loops=cfg.num_loops,
            max_chunks=cur_len,
            use_second_conv=cfg.use_second_conv,
            use_cross_pass_gate=cfg.use_cross_pass_gate,
            detach_moe_input=cfg.detach_moe_input,
            use_post_norm=cfg.use_post_norm,
            foldable_ffn=cfg.use_foldable_ffn,
            n_kv_heads=cfg.n_kv_heads,
            use_qk_norm=cfg.use_qk_norm,
            rope_theta=cfg.rope_theta,
            swa_window=cfg.swa_window,
            num_core_layers=cfg.num_core_layers,
            num_global_layers=cfg.num_global_layers,
            grad_checkpoint=cfg.grad_checkpoint,
        )

        # İçten dışa rekürsif HNetStage sarımı
        inner = self.backbone
        built_stages = []
        for d_in, d_inner, max_in_len, ratio in reversed(stage_specs):
            st = HNetStage(
                d_in=d_in,
                d_inner=d_inner,
                max_in_len=max_in_len,
                target_ratio=ratio,
                cap_factor=cfg.cap_factor,
                local_layers=cfg.local_layers,
                inner_module=inner,
                foldable_ffn=cfg.use_foldable_ffn,
                grad_checkpoint=cfg.grad_checkpoint,
            )
            built_stages.append(st)
            inner = st
        self.stage = inner
        # Dıştan içe sıra (loglama için)
        self._stages_ordered = list(reversed(built_stages))

        self.out_norm = RMSNorm(cfg.d_local)
        self.lm_head = nn.Linear(cfg.d_local, cfg.vocab_size, bias=False)
        self.mtp_projs = nn.ModuleList([
            nn.Sequential(QADLinear(cfg.d_local, cfg.d_local, bias=False), nn.SiLU())
            for _ in range(max(0, cfg.mtp_depth - 1))
        ])

        if self.chunk_mtp_weight > 0.0 and self.chunk_mtp_horizons > 0 and self.chunk_mtp_bytes > 0:
            d_c = self.stage.d_inner
            self.chunk_mtp_norm = RMSNorm(d_c)
            self.chunk_mtp_projs = nn.ModuleList([
                nn.Sequential(nn.Linear(d_c, d_c, bias=False), nn.SiLU())
                for _ in range(self.chunk_mtp_horizons)
            ])
            self.chunk_mtp_head = nn.Linear(d_c, self.chunk_mtp_bytes * cfg.vocab_size, bias=False)
        else:
            self.chunk_mtp_norm = None
            self.chunk_mtp_projs = None
            self.chunk_mtp_head = None

        self.register_buffer("last_chunk_mtp_loss", torch.zeros((), dtype=torch.float32), persistent=False)
        self._stream_cg_cache = {}

    def _clear_stream_cg_cache(self):
        if getattr(self, "_stream_cg_cache", None):
            self._stream_cg_cache.clear()

    def _apply(self, fn):
        super()._apply(fn)
        self.last_chunk_mtp_loss = self.last_chunk_mtp_loss.float()
        self._clear_stream_cg_cache()
        return self

    def train(self, mode: bool = True):
        self._clear_stream_cg_cache()
        return super().train(mode)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        self._clear_stream_cg_cache()
        for m in self.modules():
            if hasattr(m, "_invalidate_caches"):
                m._invalidate_caches()
            if hasattr(m, "_cached_fp4_w"):
                m._cached_fp4_w = None
            if hasattr(m, "_cached_conv_w_rev"):
                m._cached_conv_w_rev = None
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    @property
    def core(self) -> LoopedCoreBlock:
        return self.backbone.core

    @property
    def cores(self):
        return self.backbone.all_cores

    @property
    def stages(self):
        return self._stages_ordered

    def set_grad_checkpoint(self, enabled: bool):
        flag = bool(enabled)
        if getattr(self, "config", None) is not None:
            self.config.grad_checkpoint = flag
        self.backbone.grad_checkpoint = flag
        for st in self._stages_ordered:
            st.grad_checkpoint = flag

    def set_fold_anneal(self, alpha: float):
        for m in self.modules():
            if isinstance(m, FoldableFFN):
                m.anneal = alpha
                m.anneal_t.fill_(alpha)

    def set_dual_stream(self, enabled: bool):
        for c in self.backbone.all_cores:
            c.moe.use_dual_stream = enabled

    def fold_all(self):
        self._clear_stream_cg_cache()
        for m in self.modules():
            if isinstance(m, FoldableFFN):
                m.fold()

    def enable_fp4_qad(self, enabled: bool = True):
        self._clear_stream_cg_cache()
        # ChunkRouter (nn.Linear), lm_head ve RMSNorm otomatik olarak BF16/FP32 kalır!
        for m in self.modules():
            if isinstance(m, QADLinear):
                m.fp4_qad = enabled
                m._cached_fp4_w = None
            elif isinstance(m, HierarchicalLoopedMoE):
                m.fp4_qad = enabled
                m._invalidate_caches()

    def enable_fp8_training(self, mode: str = "auto") -> str:
        """Donanim-algilamali Rowwise FP8 egitim (E4M3 fwd / E5M2 bwd) modunu acar."""
        self._clear_stream_cg_cache()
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
        for c in self.backbone.all_cores:
            c.moe.update_load_balance_bias()

    def set_moe_bias_lr(self, lr: float):
        for c in self.backbone.all_cores:
            c.moe.set_bias_lr(lr)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor = None,
        use_mtp: bool = True,
        return_loop_probs: bool = False,
        return_logits: bool = True,
    ):
        B, L = idx.shape
        eos_id = getattr(self.config, "eos_id", None)
        if eos_id is not None:
            is_eos = idx == eos_id
            doc_start = torch.ones((B, L), device=idx.device, dtype=torch.int32)
            if L > 1:
                doc_start[:, 1:] = is_eos[:, :-1].to(torch.int32)
            doc_id = torch.cumsum(doc_start, dim=1, dtype=torch.int32)
            tgt_doc_id = doc_id + is_eos.to(torch.int32)
        else:
            doc_id = None
            tgt_doc_id = None

        h = self.byte_emb(idx)
        need_chunk_mtp = (
            (targets is not None)
            and use_mtp
            and (self.chunk_mtp_head is not None)
            and (self.chunk_mtp_weight > 0.0)
        )
        if need_chunk_mtp:
            dec_h, ratio_loss, loop_probs, chunk_info = self.stage(
                h, valid_mask=None, return_loop_probs=return_loop_probs, return_chunk_info=True, doc_id=doc_id
            )
            o_inner, dst, cur_cap = chunk_info
        else:
            dec_h, ratio_loss, loop_probs = self.stage(
                h, valid_mask=None, return_loop_probs=return_loop_probs, return_chunk_info=False, doc_id=doc_id
            )
        dec_norm = self.out_norm(dec_h)

        logits = None
        loss = None
        main_loss = None
        if targets is not None:
            if doc_id is not None:
                main_targets = torch.where(tgt_doc_id == doc_id, targets, targets.new_full((), -100))
                main_ig = -100
            else:
                main_targets = targets
                main_ig = None
            if return_logits:
                logits = self.lm_head(dec_norm)
                main_loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), main_targets.reshape(-1), ignore_index=-100)
            else:
                main_loss = chunked_linear_cross_entropy(
                    dec_norm.reshape(-1, self.d_local),
                    self.lm_head.weight,
                    main_targets.reshape(-1),
                    chunk_size=2048,
                    k_per_row=1,
                    ignore_index=main_ig,
                )
            loss = main_loss + self.ratio_loss_weight * ratio_loss

            if use_mtp and len(self.mtp_projs) > 0:
                mtp_h = dec_norm
                for k_idx, proj in enumerate(self.mtp_projs):
                    shift = k_idx + 1
                    mtp_h = mtp_h + proj(mtp_h)
                    t_shift = targets[:, shift:]
                    if doc_id is not None:
                        t_shift = torch.where(tgt_doc_id[:, shift:] == doc_id[:, :-shift], t_shift, t_shift.new_full((), -100))
                    mtp_l = chunked_linear_cross_entropy(
                        mtp_h[:, :-shift, :].reshape(-1, self.d_local),
                        self.lm_head.weight,
                        t_shift.reshape(-1),
                        chunk_size=2048,
                        k_per_row=1,
                        ignore_index=main_ig,
                    )
                    loss = loss + (0.25 / len(self.mtp_projs)) * mtp_l

            if need_chunk_mtp:
                K = self.chunk_mtp_bytes
                y_full = torch.cat([idx, targets[:, -1:]], dim=1)  # (B, L + 1) = x_0..x_L
                pad_ig = torch.full((B, K), -100, device=idx.device, dtype=torch.long)
                y_ext = torch.cat([y_full, pad_ig], dim=1)         # (B, L + 1 + K)
                byte_windows = y_ext[:, : L + K - 1].unfold(1, K, 1)  # sıfır kopya view: (B, L, K)
                if doc_id is not None:
                    y_doc_full = torch.cat([doc_id, tgt_doc_id[:, -1:]], dim=1)
                    y_doc_ext = torch.cat([y_doc_full, torch.full((B, K), -1, device=idx.device, dtype=torch.int32)], dim=1)
                    win_doc = y_doc_ext[:, : L + K - 1].unfold(1, K, 1)
                    byte_windows = torch.where(win_doc == doc_id.unsqueeze(-1), byte_windows, byte_windows.new_full((), -100))
                    doc_buf = torch.zeros((B, cur_cap + 1), device=idx.device, dtype=torch.int32)
                    doc_buf = doc_buf.scatter(1, dst, doc_id)
                    c_doc_id = doc_buf[:, :cur_cap]
                else:
                    c_doc_id = None

                tgt_buf = torch.full((B, cur_cap + 1, K), -100, device=idx.device, dtype=torch.long)
                tgt_buf = tgt_buf.scatter(1, dst.unsqueeze(-1).expand(-1, -1, K), byte_windows)
                chunk_targets = tgt_buf[:, :cur_cap, :]  # (B, cur_cap, K)

                c_h = self.chunk_mtp_norm(o_inner)
                d_c = self.stage.d_inner
                cmtp_total = loss.new_zeros((), dtype=torch.float32)
                active_h = 0
                for h_idx, proj in enumerate(self.chunk_mtp_projs):
                    shift = h_idx + 1
                    if cur_cap <= shift:
                        break
                    c_h = c_h + proj(c_h)
                    ct_s = chunk_targets[:, shift:, :]
                    if c_doc_id is not None:
                        same_c = (c_doc_id[:, shift:] == c_doc_id[:, :-shift]) & (c_doc_id[:, :-shift] > 0)
                        ct_s = torch.where(same_c.unsqueeze(-1), ct_s, ct_s.new_full((), -100))
                    cmtp_h = chunked_linear_cross_entropy(
                        c_h[:, :-shift, :].reshape(-1, d_c),
                        self.chunk_mtp_head.weight,
                        ct_s.reshape(-1, K),
                        chunk_size=512,
                        k_per_row=K,
                        ignore_index=-100,
                    )
                    cmtp_total = cmtp_total + cmtp_h
                    active_h += 1
                if active_h > 0:
                    cmtp_mean = cmtp_total / active_h
                    loss = loss + self.chunk_mtp_weight * cmtp_mean
                    if self.training:
                        with torch.no_grad():
                            self.last_chunk_mtp_loss.copy_(cmtp_mean.detach())
        else:
            logits = self.lm_head(dec_norm)

        return logits, loss, main_loss, loop_probs

    @torch.no_grad()
    def prefill_stream(self, idx: torch.Tensor, max_cache_chunks: int = None, max_new_chunks: int = None):
        """Olay-güdümlü akışkan çıkarım (prefill, B=1): paralel forward() ile eşdeğerdir."""
        assert idx.ndim == 2 and idx.size(0) == 1 and idx.size(1) >= 1, (
            f"Streaming inference B=1, S>=1 bekler, gelen: {tuple(idx.shape)}"
        )
        h = self.byte_emb(idx)
        dec_h, stage_cache = self.stage.prefill_stream(
            h, max_cache_len=max_cache_chunks, max_new_chunks=max_new_chunks
        )
        logits = self.lm_head(self.out_norm(dec_h))
        return logits, stage_cache

    @torch.no_grad()
    def decode_step(self, next_idx: torch.Tensor, cache: dict) -> torch.Tensor:
        """Tek byte adımı: b_t == 0 iken GlobalBackbone tamamen atlanır."""
        assert next_idx.ndim == 2 and next_idx.shape == (1, 1), (
            f"decode_step (1, 1) şekli bekler, gelen: {tuple(next_idx.shape)}"
        )
        h = self.byte_emb(next_idx)
        dec_h = self.stage.step_stream(h, cache)
        return self.lm_head(self.out_norm(dec_h))

    @staticmethod
    def _sample_from_logits(next_logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
        if top_k == 1:
            return next_logits.argmax(dim=-1, keepdim=True)
        inv_temp = 1.0 / max(float(temperature), 1e-6)
        if top_k is not None and top_k < next_logits.size(-1):
            v, idx_k = torch.topk(next_logits, top_k, dim=-1)
            probs = F.softmax(v.float() * inv_temp, dim=-1)
            return idx_k.gather(-1, torch.multinomial(probs, num_samples=1))
        probs = F.softmax(next_logits.float() * inv_temp, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @staticmethod
    def _copy_stream_cache(dst, src):
        if isinstance(dst, dict):
            for k, v in src.items():
                if k in ("rope_cos", "rope_sin", "arange"):
                    continue
                if isinstance(dst[k], torch.Tensor):
                    dst[k].copy_(v)
                elif isinstance(dst[k], (dict, list)):
                    TAISLMv2._copy_stream_cache(dst[k], v)
                else:
                    dst[k] = v
        elif isinstance(dst, list):
            for i in range(len(dst)):
                if isinstance(dst[i], torch.Tensor):
                    dst[i].copy_(src[i])
                elif isinstance(dst[i], (dict, list)):
                    TAISLMv2._copy_stream_cache(dst[i], src[i])
                else:
                    dst[i] = src[i]

    @staticmethod
    def _snapshot_cache(obj):
        if isinstance(obj, torch.Tensor):
            return obj.clone()
        if isinstance(obj, dict):
            return {k: TAISLMv2._snapshot_cache(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [TAISLMv2._snapshot_cache(v) for v in obj]
        return obj

    @staticmethod
    def _restore_cache(dst, src):
        if isinstance(dst, torch.Tensor):
            dst.copy_(src)
        elif isinstance(dst, dict):
            for k in dst:
                if isinstance(dst[k], (torch.Tensor, dict, list)):
                    TAISLMv2._restore_cache(dst[k], src[k])
                else:
                    dst[k] = src[k]
        elif isinstance(dst, list):
            for i in range(len(dst)):
                TAISLMv2._restore_cache(dst[i], src[i])

    @torch.no_grad()
    def _capture_stream_cg_entry(
        self,
        cache: dict,
        next_b: torch.Tensor,
        inv_temp: float,
        top_k_key: int,
        stages,
        dev: torch.device,
        dt: torch.dtype,
    ) -> dict:
        n_stages = len(stages)
        stage_caches = []
        c_ptr = cache
        for _ in range(n_stages):
            stage_caches.append(c_ptr)
            c_ptr = c_ptr["inner"]
        backbone_cache = c_ptr

        static_tok = next_b.clone()
        static_inv_temp = torch.tensor(inv_temp, device=dev, dtype=torch.float32)
        static_hs = [torch.empty((1, 1, st.d_in), device=dev, dtype=dt) for st in stages]
        static_ps = [torch.empty((1, 1), device=dev, dtype=torch.float32) for st in stages]
        static_is_bnds = [torch.empty((1, 1), device=dev, dtype=torch.bool) for _ in stages]
        static_logits = torch.empty((1, 1, self.vocab_size), device=dev, dtype=dt)

        def _make_enc_fn(s_idx: int):
            st = stages[s_idx]
            sc = stage_caches[s_idx]
            s_h = static_hs[s_idx]
            s_p = static_ps[s_idx]
            s_b = static_is_bnds[s_idx]

            def _fn():
                if s_idx == 0:
                    h = self.byte_emb(static_tok)
                else:
                    h = stages[s_idx - 1].enc_to_inner(static_hs[s_idx - 1])
                enc_hists = sc["enc_hists"]
                for i, blk in enumerate(st.enc_blocks):
                    h = blk.step_with_state_inplace(h, enc_hists[i])
                q = F.normalize(st.chunk_router.w_q(h).float(), dim=-1, eps=1e-6)
                k = F.normalize(st.chunk_router.w_k(h).float(), dim=-1, eps=1e-6)
                cos_sim = (q * sc["prev_k"]).sum(dim=-1)
                p_t = (0.5 * (1.0 - cos_sim)).clamp(0.0, 1.0)
                sc["prev_k"].copy_(k)
                s_h.copy_(h)
                s_p.copy_(p_t)
                s_b.copy_(p_t >= 0.5)

            return _fn

        def _backbone_fn():
            last_st = stages[-1]
            last_sc = stage_caches[-1]
            z_step = last_st.enc_to_inner(static_hs[-1])
            o_new = self.backbone.step_stream_static(z_step, backbone_cache)
            w_p = static_ps[-1].unsqueeze(-1)
            new_sm = w_p * o_new.float() + (1.0 - w_p) * last_sc["o_smooth"]
            last_sc["o_smooth"].copy_(new_sm)
            last_sc["o_up_proj"].copy_(last_st.inner_to_dec(new_sm.to(dt)))

        def _make_dec_fn(s_idx: int):
            st = stages[s_idx]
            sc = stage_caches[s_idx]
            s_h = static_hs[s_idx]

            def _fn():
                dec_h = st.enc_res(s_h) + sc["o_up_proj"]
                dec_hists = sc["dec_hists"]
                for i, blk in enumerate(st.dec_blocks):
                    dec_h = blk.step_with_state_inplace(dec_h, dec_hists[i])
                if s_idx == 0:
                    static_logits.copy_(self.lm_head(self.out_norm(dec_h)))
                    last_lg = static_logits[:, -1, :]
                    if top_k_key == 1:
                        static_tok.copy_(last_lg.argmax(dim=-1, keepdim=True))
                    elif top_k_key > 1:
                        v, idx_k = torch.topk(last_lg, top_k_key, dim=-1)
                        probs = F.softmax(v.float() * static_inv_temp, dim=-1)
                        static_tok.copy_(idx_k.gather(-1, torch.multinomial(probs, num_samples=1)))
                    else:
                        probs = F.softmax(last_lg.float() * static_inv_temp, dim=-1)
                        static_tok.copy_(torch.multinomial(probs, num_samples=1))
                else:
                    prev_st = stages[s_idx - 1]
                    prev_sc = stage_caches[s_idx - 1]
                    w_p = static_ps[s_idx - 1].unsqueeze(-1)
                    new_sm = w_p * dec_h.float() + (1.0 - w_p) * prev_sc["o_smooth"]
                    prev_sc["o_smooth"].copy_(new_sm)
                    prev_sc["o_up_proj"].copy_(prev_st.inner_to_dec(new_sm.to(dt)))

            return _fn

        enc_fns = [_make_enc_fn(s_idx) for s_idx in range(n_stages)]
        dec_fns = [_make_dec_fn(s_idx) for s_idx in range(n_stages)]

        saved = self._snapshot_cache(cache)
        cg_stream = torch.cuda.Stream(device=dev)
        cg_stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(cg_stream):
            for _ in range(2):
                for fn in enc_fns:
                    fn()
                _backbone_fn()
                for fn in reversed(dec_fns):
                    fn()
        torch.cuda.current_stream(dev).wait_stream(cg_stream)
        torch.cuda.synchronize(dev)

        g_encs = []
        for fn in enc_fns:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=cg_stream):
                fn()
            g_encs.append(g)
        g_backbone = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_backbone, stream=cg_stream):
            _backbone_fn()
        g_decs = []
        for fn in dec_fns:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=cg_stream):
                fn()
            g_decs.append(g)
        torch.cuda.synchronize(dev)

        self._restore_cache(cache, saved)
        del saved
        static_tok.copy_(next_b)

        bnd_counts = [0] * n_stages

        def _run_stage(s_idx: int):
            g_encs[s_idx].replay()
            if bool(static_is_bnds[s_idx].item()):
                bnd_counts[s_idx] += 1
                if s_idx + 1 < n_stages:
                    _run_stage(s_idx + 1)
                else:
                    g_backbone.replay()
            g_decs[s_idx].replay()

        return {
            "cache": cache,
            "static_tok": static_tok,
            "static_inv_temp": static_inv_temp,
            "static_hs": static_hs,
            "static_ps": static_ps,
            "static_is_bnds": static_is_bnds,
            "static_logits": static_logits,
            "g_encs": g_encs,
            "g_backbone": g_backbone,
            "g_decs": g_decs,
            "bnd_counts": bnd_counts,
            "run_stage": _run_stage,
        }

    @torch.no_grad()
    def generate_stream(
        self,
        idx: torch.Tensor,
        max_new_bytes: int = 300,
        temperature: float = 0.8,
        top_k: int = 25,
        return_stats: bool = False,
        cuda_graph: bool = True,
    ):
        self.eval()
        if max_new_bytes <= 0:
            if return_stats:
                return idx, {
                    "total_bytes": 0,
                    "boundary_bytes": 0,
                    "skip_rate": 0.0,
                    "avg_chunk_len": 0.0,
                }
            return idx

        cur = idx[:, -self.seq_len:]
        stages = self.stages
        n_stages = len(stages)
        use_cg = bool(cuda_graph and idx.is_cuda and n_stages >= 1 and max_new_bytes >= 16)
        logits, cache = self.prefill_stream(
            cur,
            max_cache_chunks=None,
            max_new_chunks=(max_new_bytes if use_cg else None),
        )
        pre_tot = cache["total_steps"]
        pre_bnd = cache["boundary_steps"]

        def _collect_stage_bnds(c_dict):
            res = []
            cur_c = c_dict
            for _ in range(n_stages):
                res.append(int(cur_c["boundary_steps"]))
                cur_c = cur_c.get("inner", {})
            return res

        pre_stage_bnds = _collect_stage_bnds(cache)
        next_b = self._sample_from_logits(logits[:, -1, :], temperature, top_k)

        extra_stage_bnds = None
        if use_cg and max_new_bytes > 1:
            dev = idx.device
            dt = logits.dtype
            c_ptr = cache
            for _ in range(n_stages):
                c_ptr = c_ptr["inner"]
            cap_bucket = int(c_ptr["prelude"]["k"].size(2))
            fp4_flag = bool(self.backbone.prelude.attn.qkv.fp4_qad)
            top_k_key = int(top_k) if (top_k is not None and top_k < self.vocab_size) else 0
            inv_temp = 1.0 / max(float(temperature), 1e-6)
            cg_key = (dev.index or 0, dt, cap_bucket, fp4_flag, top_k_key)

            entry = self._stream_cg_cache.pop(cg_key, None)
            if entry is not None:
                self._copy_stream_cache(entry["cache"], cache)
                entry["static_tok"].copy_(next_b)
                entry["static_inv_temp"].fill_(inv_temp)
            else:
                entry = self._capture_stream_cg_entry(
                    cache, next_b, inv_temp, top_k_key, stages, dev, dt
                )
                while len(self._stream_cg_cache) >= 2:
                    oldest_key = next(iter(self._stream_cg_cache))
                    del self._stream_cg_cache[oldest_key]
            self._stream_cg_cache[cg_key] = entry

            bnd_counts = entry["bnd_counts"]
            for s_i in range(n_stages):
                bnd_counts[s_i] = 0
            run_stage = entry["run_stage"]
            s_tok = entry["static_tok"]

            out_gen = torch.empty((1, max_new_bytes), device=dev, dtype=idx.dtype)
            out_gen[:, :1].copy_(next_b)
            for step_i in range(1, max_new_bytes):
                run_stage(0)
                out_gen[:, step_i : step_i + 1].copy_(s_tok)

            out = torch.cat([idx, out_gen], dim=1)
            bnd_dec = bnd_counts[0]
            extra_stage_bnds = list(bnd_counts)
            tot = pre_tot + (max_new_bytes - 1)
            bnd = pre_bnd + bnd_dec
            dec_tot = max_new_bytes - 1
            dec_bnd = bnd_dec
        else:
            gen_tokens = [next_b]
            for _ in range(max_new_bytes - 1):
                step_logits = self.decode_step(next_b, cache)
                next_b = self._sample_from_logits(step_logits[:, -1, :], temperature, top_k)
                gen_tokens.append(next_b)
            out = torch.cat([idx] + gen_tokens, dim=1)
            tot = cache["total_steps"]
            bnd = cache["boundary_steps"]
            dec_tot = tot - pre_tot
            dec_bnd = bnd - pre_bnd
            end_stage_bnds = _collect_stage_bnds(cache)
            extra_stage_bnds = [e - p for e, p in zip(end_stage_bnds, pre_stage_bnds)]

        if return_stats:
            stats = {
                "total_bytes": tot,
                "boundary_bytes": bnd,
                "skip_rate": 1.0 - (bnd / max(1, tot)),
                "avg_chunk_len": tot / max(1, bnd),
                "decode_steps": dec_tot,
                "decode_boundary_bytes": dec_bnd,
                "decode_skip_rate": 1.0 - (dec_bnd / max(1, dec_tot)),
            }
            if extra_stage_bnds is not None:
                stats["stage_decode_boundaries"] = extra_stage_bnds
            return out, stats
        return out

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_bytes: int = 300,
        temperature: float = 0.8,
        top_k: int = 25,
        use_cache: bool = True,
    ):
        if use_cache and idx.size(0) == 1:
            return self.generate_stream(
                idx, max_new_bytes=max_new_bytes, temperature=temperature, top_k=top_k
            )
        self.eval()
        for _ in range(max_new_bytes):
            cur = idx[:, -self.seq_len:]
            logits, _, _, _ = self(cur, targets=None, use_mtp=False)
            next_b = self._sample_from_logits(logits[:, -1, :], temperature, top_k)
            idx = torch.cat([idx, next_b], dim=1)
        return idx
