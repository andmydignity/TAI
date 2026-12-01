import math
from dataclasses import dataclass, asdict
import torch
import torch.nn as nn
import torch.nn.functional as F
from .kernels import (
    triton_causal_ema_scan,
    triton_cosine_boundary_prob,
    chunked_linear_cross_entropy,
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

    def __post_init__(self):
        if isinstance(self.target_ratios, str):
            parts = [s.strip() for s in self.target_ratios.split(",") if s.strip()]
            self.target_ratios = tuple(float(p) for p in parts)
        else:
            self.target_ratios = tuple(float(r) for r in self.target_ratios)
        assert len(self.target_ratios) >= 1, "target_ratios en az 1 kademe içermeli"
        assert all(r > 1.0 for r in self.target_ratios), f"target_ratios > 1.0 olmalı: {self.target_ratios}"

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.conv(self.n1(x))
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
    """v2 Global Omurga (Pre-Norm + Plain 2L-FFN): Prelude (1. KV) -> 2-Tur Looped MoE Core (1xShortConv + Dar SWA, 0 Global KV) -> Postlude (2. KV)."""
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
    ):
        super().__init__()
        self.d_global = d_global
        self.num_loops = num_loops
        self.prelude = GlobalSandwichBlock(
            d_global, n_heads, d_ff=d_expert, max_seq=max_chunks,
            use_post_norm=use_post_norm, foldable_ffn=foldable_ffn,
        )
        self.step_emb = nn.Embedding(num_loops, d_global)
        self.core = LoopedCoreBlock(
            d_model=d_global,
            n_heads=n_heads,
            d_expert=d_expert,
            num_experts=num_experts,
            top_k=top_k,
            max_patches=max_chunks,
            swa_window=min(32, max_chunks),
            use_second_conv=use_second_conv,
            use_cross_pass_gate=use_cross_pass_gate,
            detach_moe_input=detach_moe_input,
            use_post_norm=use_post_norm,
            foldable_ffn=foldable_ffn,
        )
        self.postlude = GlobalSandwichBlock(
            d_global, n_heads, d_ff=d_expert, max_seq=max_chunks,
            use_post_norm=use_post_norm, foldable_ffn=foldable_ffn,
        )
        self.global_out_norm = RMSNorm(d_global)

    def forward(
        self,
        z: torch.Tensor,
        valid_mask: torch.Tensor = None,
        return_loop_probs: bool = False,
    ):
        g = self.prelude(z)
        prev_state = None
        prev_probs = None
        loop_probs = []
        for t in range(self.num_loops):
            s_emb = self.step_emb.weight[t].view(1, 1, self.d_global)
            g_in = g
            g, cur_probs = self.core(
                g, s_emb, prev_state=prev_state, prev_probs=prev_probs, valid_mask=valid_mask
            )
            prev_state = g_in
            prev_probs = cur_probs
            if return_loop_probs:
                if valid_mask is not None:
                    vm = valid_mask.float().unsqueeze(-1)
                    mean_p = (cur_probs * vm).sum(dim=(0, 1)) / vm.sum().clamp(min=1.0)
                else:
                    mean_p = cur_probs.mean(dim=(0, 1))
                loop_probs.append(mean_p.cpu())

        g = self.global_out_norm(self.postlude(g))
        zero_ratio = z.new_zeros((), dtype=torch.float32)
        return g, zero_ratio, loop_probs

    @torch.no_grad()
    def prefill_stream(self, z: torch.Tensor, max_cache_len: int = None):
        g, pre_kv = self.prelude.prefill_with_cache(z, max_cache_len=max_cache_len)
        prev_state = None
        prev_probs = None
        loop_caches = []
        for t in range(self.num_loops):
            s_emb = self.step_emb.weight[t].view(1, 1, self.d_global)
            g_in = g
            g, cur_probs, l_cache = self.core.prefill_with_cache(
                g, s_emb, prev_state=prev_state, prev_probs=prev_probs
            )
            loop_caches.append(l_cache)
            prev_state = g_in
            prev_probs = cur_probs
        g, post_kv = self.postlude.prefill_with_cache(g, max_cache_len=max_cache_len)
        g = self.global_out_norm(g)
        return g, {"prelude": pre_kv, "loops": loop_caches, "postlude": post_kv}

    @torch.no_grad()
    def step_stream(self, z_step: torch.Tensor, cache: dict) -> torch.Tensor:
        g = self.prelude.step_with_cache(z_step, cache["prelude"])
        prev_state = None
        prev_probs = None
        for t in range(self.num_loops):
            s_emb = self.step_emb.weight[t].view(1, 1, self.d_global)
            g_in = g
            g, cur_probs = self.core.step_with_cache(
                g, s_emb, cache["loops"][t], prev_state=prev_state, prev_probs=prev_probs
            )
            prev_state = g_in
            prev_probs = cur_probs
        g = self.global_out_norm(self.postlude.step_with_cache(g, cache["postlude"]))
        return g

    @torch.no_grad()
    def step_stream_static(self, z_step: torch.Tensor, cache: dict) -> torch.Tensor:
        """CUDA Graph uyumlu sıfır host-sync sabit-şekilli global adım."""
        g = self.prelude.step_with_cache_static(z_step, cache["prelude"])
        prev_state = None
        prev_probs = None
        for t in range(self.num_loops):
            s_emb = self.step_emb.weight[t].view(1, 1, self.d_global)
            g_in = g
            g, cur_probs = self.core.step_with_cache_static(
                g, s_emb, cache["loops"][t], prev_state=prev_state, prev_probs=prev_probs
            )
            prev_state = g_in
            prev_probs = cur_probs
        g = self.global_out_norm(self.postlude.step_with_cache_static(g, cache["postlude"]))
        return g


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
    ):
        super().__init__()
        self.d_in = d_in
        self.d_inner = d_inner
        self.max_in_len = max_in_len
        self.target_ratio = float(target_ratio)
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
    ):
        B, L, _ = x.shape

        # 1) Lokal nedensel konvolüsyon kodlayıcı
        h = x
        for blk in self.enc_blocks:
            h = blk(h)

        # 2) Kosinüs sınır tahmini
        p, b = self.chunk_router(h)
        if valid_mask is not None:
            b = b & valid_mask

        # 3) Zero-sync sağ-pad'li bounded paketleme (cur_cap <= self.m_cap sabit garantili)
        cur_cap = self.m_cap if (L == self.max_in_len or L > self.m_cap) else L
        chunk_idx_raw = torch.cumsum(b.to(torch.int64), dim=1) - 1
        valid_b = b & (chunk_idx_raw < cur_cap)
        m_t = torch.cumsum(valid_b.to(torch.int64), dim=1) - 1
        M_b = valid_b.to(torch.int64).sum(dim=1)

        # bias=False gereği scatter sonrası enc_to_inner ve gather öncesi inner_to_dec matematiksel olarak özdeştir (2.67x az FLOP!)
        dst = torch.where(valid_b, m_t, torch.full_like(m_t, cur_cap))
        h_buf = h.new_zeros((B, cur_cap + 1, self.d_in))
        h_buf = h_buf.scatter(1, dst.unsqueeze(-1).expand(-1, -1, self.d_in), h)
        z_packed = self.enc_to_inner(h_buf[:, :cur_cap, :])

        p_buf = torch.ones((B, cur_cap + 1), device=h.device, dtype=torch.float32)
        p_buf = p_buf.scatter(1, dst, p)
        p_packed = p_buf[:, :cur_cap]

        inner_valid_mask = torch.arange(cur_cap, device=h.device, dtype=torch.int64).unsqueeze(0) < M_b.unsqueeze(1)

        # 4) İç kademe veya Global Backbone
        o_inner, inner_ratio_loss, loop_probs = self.inner(
            z_packed, valid_mask=inner_valid_mask, return_loop_probs=return_loop_probs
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
            dec_h = blk(dec_h)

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
    def prefill_stream(self, x: torch.Tensor, max_cache_len: int = None):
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
        else:
            inner_cap = self.m_cap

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

    def _apply(self, fn):
        super()._apply(fn)
        self.last_chunk_mtp_loss = self.last_chunk_mtp_loss.float()
        return self

    @property
    def core(self) -> LoopedCoreBlock:
        return self.backbone.core

    @property
    def stages(self):
        return self._stages_ordered

    def set_fold_anneal(self, alpha: float):
        for m in self.modules():
            if isinstance(m, FoldableFFN):
                m.anneal = alpha
                m.anneal_t.fill_(alpha)

    def set_dual_stream(self, enabled: bool):
        self.backbone.core.moe.use_dual_stream = enabled

    def fold_all(self):
        for m in self.modules():
            if isinstance(m, FoldableFFN):
                m.fold()

    def enable_fp4_qad(self, enabled: bool = True):
        # ChunkRouter (nn.Linear), lm_head ve RMSNorm otomatik olarak BF16/FP32 kalır!
        for m in self.modules():
            if isinstance(m, QADLinear):
                m.fp4_qad = enabled
                m._cached_fp4_w = None
            elif isinstance(m, HierarchicalLoopedMoE):
                m.fp4_qad = enabled
                m._invalidate_caches()

    def update_moe_biases(self):
        self.backbone.core.moe.update_load_balance_bias()

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor = None,
        use_mtp: bool = True,
        return_loop_probs: bool = False,
        return_logits: bool = True,
    ):
        h = self.byte_emb(idx)
        need_chunk_mtp = (
            (targets is not None)
            and use_mtp
            and (self.chunk_mtp_head is not None)
            and (self.chunk_mtp_weight > 0.0)
        )
        if need_chunk_mtp:
            dec_h, ratio_loss, loop_probs, chunk_info = self.stage(
                h, valid_mask=None, return_loop_probs=return_loop_probs, return_chunk_info=True
            )
            o_inner, dst, cur_cap = chunk_info
        else:
            dec_h, ratio_loss, loop_probs = self.stage(
                h, valid_mask=None, return_loop_probs=return_loop_probs, return_chunk_info=False
            )
        dec_norm = self.out_norm(dec_h)

        logits = None
        loss = None
        main_loss = None
        if targets is not None:
            if return_logits:
                logits = self.lm_head(dec_norm)
                main_loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1))
            else:
                main_loss = chunked_linear_cross_entropy(
                    dec_norm.reshape(-1, self.d_local),
                    self.lm_head.weight,
                    targets.reshape(-1),
                    chunk_size=2048,
                    k_per_row=1,
                    ignore_index=None,
                )
            loss = main_loss + self.ratio_loss_weight * ratio_loss

            if use_mtp and len(self.mtp_projs) > 0:
                mtp_h = dec_norm
                for k_idx, proj in enumerate(self.mtp_projs):
                    shift = k_idx + 1
                    mtp_h = mtp_h + proj(mtp_h)
                    mtp_l = chunked_linear_cross_entropy(
                        mtp_h[:, :-shift, :].reshape(-1, self.d_local),
                        self.lm_head.weight,
                        targets[:, shift:].reshape(-1),
                        chunk_size=2048,
                        k_per_row=1,
                        ignore_index=None,
                    )
                    loss = loss + (0.25 / len(self.mtp_projs)) * mtp_l

            if need_chunk_mtp:
                B, L = idx.shape
                K = self.chunk_mtp_bytes
                y_full = torch.cat([idx, targets[:, -1:]], dim=1)  # (B, L + 1) = x_0..x_L
                pad_ig = torch.full((B, K), -100, device=idx.device, dtype=torch.long)
                y_ext = torch.cat([y_full, pad_ig], dim=1)         # (B, L + 1 + K)
                byte_windows = y_ext[:, : L + K - 1].unfold(1, K, 1)  # sıfır kopya view: (B, L, K)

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
                    cmtp_h = chunked_linear_cross_entropy(
                        c_h[:, :-shift, :].reshape(-1, d_c),
                        self.chunk_mtp_head.weight,
                        chunk_targets[:, shift:, :].reshape(-1, K),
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
    def prefill_stream(self, idx: torch.Tensor, max_cache_chunks: int = None):
        """Olay-güdümlü akışkan çıkarım (prefill, B=1): paralel forward() ile eşdeğerdir."""
        assert idx.ndim == 2 and idx.size(0) == 1 and idx.size(1) >= 1, (
            f"Streaming inference B=1, S>=1 bekler, gelen: {tuple(idx.shape)}"
        )
        h = self.byte_emb(idx)
        dec_h, stage_cache = self.stage.prefill_stream(h, max_cache_len=max_cache_chunks)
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
        scaled = next_logits.float() / max(float(temperature), 1e-6)
        if top_k is not None:
            v, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
            scaled[scaled < v[:, [-1]]] = -float("inf")
        probs = F.softmax(scaled, dim=-1)
        return torch.multinomial(probs, num_samples=1)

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
        use_cg = bool(cuda_graph and idx.is_cuda and len(self.stages) == 1 and max_new_bytes >= 16)
        max_cache_chunks = max(self.stage.m_cap, cur.size(1) + max_new_bytes + 16) if use_cg else None
        logits, cache = self.prefill_stream(cur, max_cache_chunks=max_cache_chunks)
        pre_tot = cache["total_steps"]
        pre_bnd = cache["boundary_steps"]

        gen_tokens = []
        next_b = self._sample_from_logits(logits[:, -1, :], temperature, top_k)
        gen_tokens.append(next_b)

        if use_cg and max_new_bytes > 1:
            stage = self.stage
            dev = idx.device
            dt = logits.dtype
            static_tok = next_b.clone()
            static_h = torch.empty((1, 1, self.d_local), device=dev, dtype=dt)
            static_p_t = torch.empty((1, 1), device=dev, dtype=torch.float32)
            static_is_bnd = torch.empty((1, 1), device=dev, dtype=torch.bool)
            static_logits = torch.empty((1, 1, self.vocab_size), device=dev, dtype=dt)

            def _enc_step():
                h = self.byte_emb(static_tok)
                enc_hists = cache["enc_hists"]
                for i, blk in enumerate(stage.enc_blocks):
                    h = blk.step_with_state_inplace(h, enc_hists[i])
                q = F.normalize(stage.chunk_router.w_q(h).float(), dim=-1, eps=1e-6)
                k = F.normalize(stage.chunk_router.w_k(h).float(), dim=-1, eps=1e-6)
                cos_sim = (q * cache["prev_k"]).sum(dim=-1)
                p_t = (0.5 * (1.0 - cos_sim)).clamp(0.0, 1.0)
                cache["prev_k"].copy_(k)
                static_h.copy_(h)
                static_p_t.copy_(p_t)
                static_is_bnd.copy_(p_t >= 0.5)

            def _inner_step():
                z_step = stage.enc_to_inner(static_h)
                o_new = self.backbone.step_stream_static(z_step, cache["inner"])
                w_p = static_p_t.unsqueeze(-1)
                new_sm = w_p * o_new.float() + (1.0 - w_p) * cache["o_smooth"]
                cache["o_smooth"].copy_(new_sm)
                cache["o_up_proj"].copy_(stage.inner_to_dec(new_sm.to(dt)))

            def _dec_step():
                dec_h = stage.enc_res(static_h) + cache["o_up_proj"]
                dec_hists = cache["dec_hists"]
                for i, blk in enumerate(stage.dec_blocks):
                    dec_h = blk.step_with_state_inplace(dec_h, dec_hists[i])
                static_logits.copy_(self.lm_head(self.out_norm(dec_h)))

            saved = self._snapshot_cache(cache)
            cg_stream = torch.cuda.Stream(device=dev)
            cg_stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(cg_stream):
                for _ in range(2):
                    _enc_step()
                    _inner_step()
                    _dec_step()
            torch.cuda.current_stream(dev).wait_stream(cg_stream)
            torch.cuda.synchronize(dev)

            g_enc = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_enc, stream=cg_stream):
                _enc_step()
            g_inner = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_inner, stream=cg_stream):
                _inner_step()
            g_dec = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_dec, stream=cg_stream):
                _dec_step()
            torch.cuda.synchronize(dev)

            self._restore_cache(cache, saved)
            del saved

            bnd_dec = 0
            for _ in range(max_new_bytes - 1):
                static_tok.copy_(next_b)
                g_enc.replay()
                if bool(static_is_bnd.item()):
                    g_inner.replay()
                    bnd_dec += 1
                g_dec.replay()
                next_b = self._sample_from_logits(static_logits[:, -1, :], temperature, top_k)
                gen_tokens.append(next_b)

            tot = pre_tot + (max_new_bytes - 1)
            bnd = pre_bnd + bnd_dec
            dec_tot = max_new_bytes - 1
            dec_bnd = bnd_dec
            del g_enc, g_inner, g_dec
        else:
            for _ in range(max_new_bytes - 1):
                step_logits = self.decode_step(next_b, cache)
                next_b = self._sample_from_logits(step_logits[:, -1, :], temperature, top_k)
                gen_tokens.append(next_b)
            tot = cache["total_steps"]
            bnd = cache["boundary_steps"]
            dec_tot = tot - pre_tot
            dec_bnd = bnd - pre_bnd

        out = torch.cat([idx] + gen_tokens, dim=1)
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
