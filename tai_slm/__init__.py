__version__ = "0.2.0"

from .data import (
    ByteSource,
    MemmapByteSource,
    StreamByteSource,
    TextFileByteSource,
    HuggingFaceByteSource,
    open_memmap_splits,
    TorchBatchFeeder,
    JaxBatchFeeder,
    sample_torch_batch,
    sample_jax_batch,
    load_memmap_bytes,
    get_batch,
    AsyncMemmapPrefetcher,
)
from .trainer import TrainConfig, train, resolve_backend

_CORE_EXPORTS = [
    "__version__",
    "ByteSource",
    "MemmapByteSource",
    "StreamByteSource",
    "TextFileByteSource",
    "HuggingFaceByteSource",
    "open_memmap_splits",
    "TorchBatchFeeder",
    "JaxBatchFeeder",
    "sample_torch_batch",
    "sample_jax_batch",
    "load_memmap_bytes",
    "get_batch",
    "AsyncMemmapPrefetcher",
    "TrainConfig",
    "train",
    "resolve_backend",
]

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
        triton_qkv_qk_norm_rope,
        triton_head_gate_transpose,
        triton_shortconv_step_inplace,
        triton_moe_step_single,
        detect_torch_fp8_mode,
        fp8_rowwise_linear,
        BF16SRAdamW,
        BF16SRMuonHybrid,
        split_muon_adam_params,
    )

    def build_model(version: str = "v1", config=None, **kwargs):
        """Birleşik model fabrikası: version='v1' (16B BLT) veya 'v2' (H-Net Dynamic Chunking)."""
        ver = str(version).lower().strip()
        if ver in ("v1", "v1.1", "1"):
            return TAISLM(config=config, **kwargs)
        if ver in ("v2", "v2.0", "2"):
            return TAISLMv2(config=config, **kwargs)
        raise ValueError(f"Desteklenmeyen model sürümü: {version!r} ('v1' veya 'v2' olmalı)")

    __all__ = _CORE_EXPORTS + [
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
        "triton_qkv_qk_norm_rope",
        "triton_head_gate_transpose",
        "triton_shortconv_step_inplace",
        "triton_moe_step_single",
        "detect_torch_fp8_mode",
        "fp8_rowwise_linear",
        "BF16SRAdamW",
        "BF16SRMuonHybrid",
        "split_muon_adam_params",
    ]
except ImportError:
    # Saf JAX/TPU ortamlarında (torch/triton kurulu değilken) tai_slm.jax_slm, tai_slm.data ve tai_slm.trainer doğrudan içe aktarılabilir.
    __all__ = list(_CORE_EXPORTS)
