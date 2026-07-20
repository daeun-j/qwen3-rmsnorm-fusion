"""GPTQ W4A16 quantization for the FUSED Qwen3 checkpoint.

This subpackage quantizes the *already RMSNorm-fused* bf16 checkpoint produced by
``scripts/fuse_model.py`` into a ``compressed-tensors`` checkpoint that SGLang/vLLM
can serve with ``--quantization compressed-tensors``.

Pipeline position (see repo contract):

    baseline -> RMSNorm+Linear fusion (BF16) -> validate -> *** GPTQ W4A16 *** ->
    SGLang serve -> benchmark + eval -> compare -> document

Why fusion MUST precede quantization
------------------------------------
Fusion absorbs each decoder layer's ``input_layernorm`` gamma into the q/k/v
projection weights (``W_new = W * gamma`` in fp32, cast back to bf16) and sets the
LayerNorm weight to all-ones (identity). If we quantized *first*, the GPTQ error
compensation would be computed against the un-scaled weights and the later gamma
absorption would (a) require re-quantizing and (b) push values outside the ranges
GPTQ already calibrated for. By quantizing the fused checkpoint, the absorbed gamma
is preserved *inside* the 4-bit packed weights, so the served model is
mathematically equivalent to baseline (stock RMSNorm with gamma=1 still divides by
rms(x); the baked weights complete the matmul). NEVER quantize before fusing.

Public API
----------
``quantize_gptq``  -- CLI + ``run_gptq_quantization(...)`` entry point.
``calibration``    -- ``get_calibration_dataset(name, num_samples, seq_len, tokenizer)``.
"""

from quant.calibration import get_calibration_dataset

__all__ = ["get_calibration_dataset"]
