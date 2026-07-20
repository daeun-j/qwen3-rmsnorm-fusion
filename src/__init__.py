"""Qwen3 RMSNorm + Linear fusion package.

Public API (faithful port of the qwen3-rmsnorm-fusion reference; see the SHARED
REPO CONTRACT):

  weight_transform:
    compute_fused_weights_rmsnorm(rms_norm, linear) -> (W_new, b_new, h, eps)
    compute_fused_weights_rmsnorm_combined(rms_norm, linears) ->
        (W_combined, b_combined, split_sizes, h, eps)
    transform_qwen3_layer(decoder_layer) -> {"attn_qkv": (...)}
    restore_qkv_from_combined(W_combined, split_sizes, gamma) -> [W_q, W_k, W_v]

  fused_forward:
    FusedRMSNormCombinedLinearV1   (custom CUDA kernel, 256-thread normalize)
    FusedRMSNormCombinedLinearV3   (custom CUDA kernel, 512-thread Welford)
    FusedRMSNormCombinedLinearV2   (pure-PyTorch side-CUDA-stream, no kernel)

  patch_qwen3:
    patch_qwen3_model(model, device=None, variant='V3') -> model

The custom-kernel forward path (V1/V3) and the side-stream path (V2) are for the
HF-runtime fused benchmark.  Serving with SGLang uses the OFFLINE-baked
checkpoint (scripts/fuse_model.py) on stock SGLang and needs no custom kernel.

Note: ``fused_forward`` imports the JIT-compiled CUDA handle
``from src.load_cuda import denominator_cuda`` at module import time, which
requires a CUDA toolchain.  The weight_transform helpers and patch_qwen3 entry
point are imported lazily here so that ``import src.weight_transform`` works on a
CPU-only dev machine without triggering the CUDA build.
"""

from src.weight_transform import (
    compute_fused_weights_rmsnorm,
    compute_fused_weights_rmsnorm_combined,
    transform_qwen3_layer,
    restore_qkv_from_combined,
)

__all__ = [
    "compute_fused_weights_rmsnorm",
    "compute_fused_weights_rmsnorm_combined",
    "transform_qwen3_layer",
    "restore_qkv_from_combined",
    "FusedRMSNormCombinedLinearV1",
    "FusedRMSNormCombinedLinearV2",
    "FusedRMSNormCombinedLinearV3",
    "patch_qwen3_model",
]


def __getattr__(name):
    """Lazily expose the CUDA-dependent symbols.

    ``fused_forward`` / ``patch_qwen3`` import the JIT-compiled CUDA extension at
    module load, so they are only imported on first access (PEP 562).  This keeps
    ``import src`` and the pure-Python weight_transform API usable on machines
    without a CUDA toolchain.
    """
    if name in (
        "FusedRMSNormCombinedLinearV1",
        "FusedRMSNormCombinedLinearV2",
        "FusedRMSNormCombinedLinearV3",
    ):
        from src import fused_forward

        return getattr(fused_forward, name)
    if name == "patch_qwen3_model":
        from src.patch_qwen3 import patch_qwen3_model

        return patch_qwen3_model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
