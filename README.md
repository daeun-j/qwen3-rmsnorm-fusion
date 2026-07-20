# qwen3-rmsnorm-fusion

RMSNorm + Linear fusion for **Qwen3-Coder-480B-A35B-Instruct**.

Each decoder layer's `input_layernorm` scale (γ) is absorbed into the QKV projection weights offline, so the runtime executes a **single (matmul + RMS-divide) kernel** instead of a separate norm pass followed by the projection — removing one HBM round-trip of the hidden state per attention block.

---

## What this does

```
RMSNorm(x) = x / rms(x) · γ              rms(x) = sqrt(mean(x²) + eps)
Linear(RMSNorm(x)) = (x / rms(x)) @ (W · γ)ᵀ

⇒  fold γ into the weight once, offline:   W_new = W · γ
   runtime:   out = (x @ W_newᵀ) / rms(x)        ← one fused kernel
```

The three Q/K/V projections sharing `input_layernorm` are concatenated into one combined weight, so a single **(RMS-divide + combined matmul)** replaces **(RMSNorm + 3× Linear)**. MoE MLP is excluded.

---

## Repo layout

```
├── csrc/                  # CUDA kernels: fused RMSNorm-normalize (V1 256t / V3 512t)
├── src/                   # fused_forward (V1/V2/V3), weight_transform (W·γ), patch
├── benchmark_rmsnorm_linear_fusion.py   # single-layer latency / equivalence bench
├── run_fusion_ct.py       # compressed-tensors NVFP4 loader front-end
├── quant/                 # GPTQ W4A16 (quantize_gptq, fuse_and_quant, calibration)
├── bench/                 # evaluate_accuracy, validate_nvfp4_sanity (pass@1)
├── scripts/               # run_itamar_bench_layers.sh, fuse, download, setup
└── results/
    └── itamar_bench/      # raw per-layer CSVs (V1/V2/V3)
```

---

## Quick start

```bash
bash scripts/setup_runtime.sh && source .venv/bin/activate

# checkpoints laid out as models/{non-fused,fused}
ln -sfn /path/non-fused  bench/models/non-fused
ln -sfn /path/fused      bench/models/fused

# single-layer fusion benchmark (V3 = 512-thread CUDA kernel)
python run_fusion_ct.py --dir bench --layer-path model.layers.0.self_attn --fusion-variant V3

# sweep layers × variants
for V in V1 V2 V3; do
  SCRIPT=run_fusion_ct.py scripts/run_itamar_bench_layers.sh \
    --dir bench --layers "0 30 61" --fusion-variant "$V"
done
```

---

## Benchmarking

One self-attention layer in isolation, across a `(batch × seq)` sweep — full-model MoE experts would dilute the fusion's contribution (Amdahl).

| Mode | Compares | Signal |
|------|----------|--------|
| **runtime-patch** (`--fusion-variant V1/V2/V3`) | `stock(norm→QKV)` vs fused kernel, **same dequantized weights** | the real kernel speedup |
| **checkpoints** (default) | `fused` ckpt vs `non-fused` ckpt | ≈1.0× (numerical fold check) |

| Variant | Kernel | Threads/block |
|---|---|---|
| **V1** | custom CUDA | 256 |
| **V2** | PyTorch ops + async side stream | — |
| **V3** | custom CUDA (Welford) | 512 |

---

## Results

Layers 0 / 30 / 61 mean of Qwen3-Coder-480B ( `hidden = 6144` ), `cuda:0`, BF16, 50 warmup / 200 measured iters. Raw CSVs in [results/itamar_bench/](results/itamar_bench/).

`runtime-patch`, **V3 — best variant (512-thread CUDA kernel, recommended)**:

| batch | seq | fused (ms) | non-fused (ms) | speedup | cosine sim |
|------:|----:|-----------:|---------------:|:-------:|-----------:|
| 1 | 128 | 0.168 | 0.247 | **1.47×** | 0.999987 |
| 1 | 512 | 0.423 | 0.391 | 0.93× | 0.999987 |
| 1 | 2048 | 1.454 | 1.560 | 1.07× | 0.999991 |
| 8 | 128 | 0.772 | 0.717 | 0.93× | 0.999990 |
| 8 | 512 | 3.054 | 3.189 | 1.04× | 0.999992 |
| 8 | 2048 | 12.768 | 13.804 | 1.08× | 0.999993 |
| 32 | 128 | 3.068 | 3.206 | 1.05× | 0.999992 |
| 32 | 512 | 12.802 | 13.850 | 1.08× | 0.999993 |
| 32 | 2048 | 50.995 | 54.883 | 1.08× | 0.999993 |

- **Peak 1.47× at batch1/seq128** (memory-bound), decaying to ~1.07–1.08× as the QKV GEMM saturates the tensor cores (compute-bound).
- **V3 is the best variant** (512-thread CUDA, ties V1, beats the PyTorch-stream V2 which regresses below 1.0× at large batch/seq from fixed op-dispatch overhead). Per-variant CSVs: `results/itamar_bench/bench_all_layers_self_attn_fused{V1,V2,V3}.csv`.
- **Numerically equivalent:** cosine ≥ 0.99998, max|diff| ≈ 5e-4, KL ≈ 0.
- **Single fusion site.** Qwen3 is standard GQA (not MLA): one `input_layernorm` per block feeding the block's largest matmul, so the norm is ~1.6% of the module's HBM traffic — ~1.5× is the structural ceiling here, not a kernel limit.

---

## Quantization (in scope)

Fusion folds γ into the weights GPTQ then calibrates on, so the absorbed γ is preserved inside the 4-bit tensors. **Never quantize before fusing.**

```bash
# fused arm: base → fusion → GPTQ W4A16 (one process)
python -m quant.fuse_and_quant --model-path <base> --output-dir fused-gptq-w4a16 \
  --bits 4 --group-size 128 --calib-dataset wikitext --num-calib-samples 512

# evaluate (perplexity + top-1 agreement vs base; pass@1 via bench/validate_nvfp4_sanity.py)
EVAL_SHARD=1 python bench/evaluate_accuracy.py --model-path fused-gptq-w4a16 \
  --baseline-path <base> --tasks "gsm8k" --out results/accuracy_fused.json
```

---

## Notes

- BF16 kernel; NVFP4 weights are dequantized to BF16 before the kernel runs (isolates the fusion effect, not a live-FP4 measurement).
- `run_fusion_ct.py` loads compressed-tensors NVFP4 (`weight_packed` + `weight_scale[fp8]` + `weight_global_scale`, group 16) by scanning shards directly.
- Hardware: RTX PRO 6000 Blackwell (SM120). V1/V3 JIT-compile the CUDA kernel on first import (needs `nvcc`).
