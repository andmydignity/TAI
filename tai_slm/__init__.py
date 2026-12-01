__version__ = "0.2.0"

from .trainer import TrainConfig, train, resolve_backend

try:
    from .model import (
        TAISLM,
        TAISLMConfig,
        FoldableFFN,
        HeadWiseGatedAttention,
        GatedShortConvLayer,
        HierarchicalLoopedMoE,
        QADLinear,
        RMSNorm,
    )
    from .model_v2 import (
        TAISLMv2,
        TAISLMv2Config,
        HNetStage,
        ChunkRouter,
        LocalConvBlock,
        GlobalBackbone,
        compute_m_cap,
    )
    from .kernels import (
        triton_sparse_moe,
        triton_gated_shortconv,
        triton_causal_ema_scan,
        triton_fp4_fakequant,
        triton_plain_2l_ffn,
        triton_cosine_boundary_prob,
        chunked_linear_cross_entropy,
        BF16SRAdamW,
        BF16SRMuonHybrid,
        split_muon_adam_params,
    )
    from .data import (
        load_memmap_bytes,
        get_batch,
        AsyncMemmapPrefetcher,
    )

    def build_model(version: str = "v1", config=None, **kwargs):
        """Birleşik model fabrikası: version='v1' (16B BLT) veya 'v2' (H-Net Dynamic Chunking)."""
        ver = str(version).lower().strip()
        if ver in ("v1", "v1.1", "1"):
            return TAISLM(config=config, **kwargs)
        if ver in ("v2", "v2.0", "2"):
            return TAISLMv2(config=config, **kwargs)
        raise ValueError(f"Desteklenmeyen model sürümü: {version!r} ('v1' veya 'v2' olmalı)")

    __all__ = [
        "__version__",
        "TrainConfig",
        "train",
        "resolve_backend",
        "build_model",
        "TAISLM",
        "TAISLMConfig",
        "TAISLMv2",
        "TAISLMv2Config",
        "HNetStage",
        "ChunkRouter",
        "LocalConvBlock",
        "GlobalBackbone",
        "compute_m_cap",
        "FoldableFFN",
        "HeadWiseGatedAttention",
        "GatedShortConvLayer",
        "HierarchicalLoopedMoE",
        "QADLinear",
        "RMSNorm",
        "triton_sparse_moe",
        "triton_gated_shortconv",
        "triton_causal_ema_scan",
        "triton_fp4_fakequant",
        "triton_plain_2l_ffn",
        "triton_cosine_boundary_prob",
        "chunked_linear_cross_entropy",
        "BF16SRAdamW",
        "BF16SRMuonHybrid",
        "split_muon_adam_params",
        "load_memmap_bytes",
        "get_batch",
        "AsyncMemmapPrefetcher",
    ]
except ImportError:
    # Saf JAX/TPU ortamlarında (torch/triton kurulu değilken) tai_slm.jax_slm ve tai_slm.trainer doğrudan içe aktarılabilir.
    __all__ = ["__version__", "TrainConfig", "train", "resolve_backend"]
