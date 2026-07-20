#!/usr/bin/env bash
# =============================================================================
# run_experiment.sh — two GPTQ arms, then evaluate + compare.
#
#   arm A (non-fused) : base ───────────────► GPTQ
#   arm B (fused)     : base ─► RMSNorm fuse ─► GPTQ
#
# Question: does folding input_layernorm into q/k/v BEFORE GPTQ change the
# quantized model's quality vs quantizing the stock base directly?
#
# Env knobs (defaults in []):
#   BASE_MODEL [Qwen/Qwen3-Coder-480B-A35B-Instruct]
#   OUT_DIR [artifacts]   BITS [4]   GROUP_SIZE [128]
#   CALIB_DATASET [wikitext]   NUM_CALIB_SAMPLES [512]   TASKS [gsm8k]
# =============================================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"; cd "$REPO"

BASE="${BASE_MODEL:-Qwen/Qwen3-Coder-480B-A35B-Instruct}"
OUT="${OUT_DIR:-artifacts}"
BITS="${BITS:-4}"; GROUP="${GROUP_SIZE:-128}"
CALIB="${CALIB_DATASET:-wikitext}"; NSAMP="${NUM_CALIB_SAMPLES:-512}"
TASKS="${TASKS:-gsm8k}"

NONFUSED="$OUT/base-gptq-w4a16"
FUSED="$OUT/fused-gptq-w4a16"
mkdir -p "$OUT"

echo "### arm A (non-fused): base -> GPTQ"
python -m quant.quantize_gptq --model-path "$BASE" --output-dir "$NONFUSED" \
  --bits "$BITS" --group-size "$GROUP" --calib-dataset "$CALIB" --num-calib-samples "$NSAMP"

echo "### arm B (fused): base -> fusion -> GPTQ"
python -m quant.fuse_and_quant --model-path "$BASE" --output-dir "$FUSED" \
  --bits "$BITS" --group-size "$GROUP" --calib-dataset "$CALIB" --num-calib-samples "$NSAMP"

echo "### evaluate both arms (perplexity + top-1 agreement vs base)"
for ARM in "$NONFUSED" "$FUSED"; do
  EVAL_SHARD=1 EVAL_GPU_MEM_GIB=90 python bench/evaluate_accuracy.py \
    --model-path "$ARM" --baseline-path "$BASE" --tasks "$TASKS" \
    --ppl-max-length 2048 --ppl-stride 1024 \
    --out "results/accuracy_$(basename "$ARM").json"
done

echo "### done -> results/accuracy_base-gptq-w4a16.json , results/accuracy_fused-gptq-w4a16.json"
