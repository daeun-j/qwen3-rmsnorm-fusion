"""Benchmark and evaluation utilities for the Qwen3 RMSNorm-fusion + GPTQ pipeline.

Modules:
    benchmark         -- offline HuggingFace runtime benchmark (baseline/fused/fused-gptq).
    benchmark_sglang  -- async client benchmark against a running SGLang OpenAI-compatible server.
    evaluate_accuracy -- wikitext perplexity, top-1 token agreement, optional lm-eval pass-through.
"""

__all__ = ["benchmark", "benchmark_sglang", "evaluate_accuracy"]
