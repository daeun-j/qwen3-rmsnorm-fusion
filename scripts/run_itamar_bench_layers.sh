#!/usr/bin/env bash
# =============================================================================
# run_itamar_bench_layers.sh -- drive Itamar's benchmark_rmsnorm_linear_fusion.py
# across MULTIPLE layers.
#
# Itamar's script benchmarks ONE --layer-path per run and OVERWRITES
# benchmark_results.csv each time (no layer column). This wrapper loops over
# layers, preserves each run's CSV per-layer, and merges them with a `layer`
# column into one file.
#
#   First do a quick representative sample, then later the full sweep:
#     scripts/run_itamar_bench_layers.sh --sample          # 3 layers: first/mid/last
#     scripts/run_itamar_bench_layers.sh --sample 5        # 5 evenly-spaced layers
#     scripts/run_itamar_bench_layers.sh --layers "0 30 61"
#     scripts/run_itamar_bench_layers.sh --all             # every decoder layer
#
# NOTE: the repo-adapted benchmark is LAYER-SCOPED (reads only the target layer's
# tensors and dequantizes NVFP4->bf16), so it no longer reloads the full ~273 GB
# models per run -- each layer is a few hundred MB (attn) to tens of GB (one MoE
# layer). Sweeping many layers is now cheap; --skip-existing still resumes.
#
# Env / flags:
#   BENCH_DIR / --dir          bench root holding models/{non-fused,fused}  (required)
#   SCRIPT                     path to benchmark_rmsnorm_linear_fusion.py
#                              (default: ./benchmark_rmsnorm_linear_fusion.py)
#   MODULE / --module          submodule under each layer: self_attn | mlp
#                              (default: self_attn -- the RMSNorm+QKV fusion site)
#   FUSION_VARIANT / --fusion-variant   empty=two-checkpoint compare (default);
#                              V1|V2|V3=fusion mode (stock vs repo fused kernel on
#                              the SAME weights). Requires MODULE=self_attn.
#   FUSION_SRC / --fusion-src  non-fused|fused -- weights source for fusion mode.
#   OUT_DIR                     where per-layer + merged CSVs go
#                              (default: results/itamar_bench)
#   --skip-existing            skip layers whose per-layer CSV already exists
#
#   # fusion-mode sweep example:
#   scripts/run_itamar_bench_layers.sh --dir DIR --sample --fusion-variant V2
# =============================================================================
set -euo pipefail

BENCH_DIR="${BENCH_DIR:-}"
SCRIPT="${SCRIPT:-benchmark_rmsnorm_linear_fusion.py}"
MODULE="${MODULE:-self_attn}"
OUT_DIR="${OUT_DIR:-results/itamar_bench}"
FUSION_VARIANT="${FUSION_VARIANT:-}"   # empty=two-checkpoint compare; V1|V2|V3=fusion mode
FUSION_SRC="${FUSION_SRC:-}"           # non-fused|fused (weights source for fusion mode)

MODE="sample"          # sample | all | explicit
SAMPLE_COUNT=3
EXPLICIT_LAYERS=""
SKIP_EXISTING=0

log() { printf '[bench-layers] %s\n' "$*"; }
err() { printf '[bench-layers][ERROR] %s\n' "$*" >&2; }

# ---- Args -------------------------------------------------------------------
while [ "$#" -gt 0 ]; do
  case "$1" in
    --dir)            BENCH_DIR="$2"; shift 2 ;;
    --module)         MODULE="$2"; shift 2 ;;
    --fusion-variant) FUSION_VARIANT="$2"; shift 2 ;;
    --fusion-src)     FUSION_SRC="$2"; shift 2 ;;
    --sample)         MODE="sample"
                      if [ "${2:-}" ] && [[ "${2:-}" =~ ^[0-9]+$ ]]; then SAMPLE_COUNT="$2"; shift; fi
                      shift ;;
    --all)            MODE="all"; shift ;;
    --layers)         MODE="explicit"; EXPLICIT_LAYERS="$2"; shift 2 ;;
    --skip-existing)  SKIP_EXISTING=1; shift ;;
    -h|--help)        grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) err "Unknown argument: $1"; exit 1 ;;
  esac
done

[ -n "${BENCH_DIR}" ] || { err "BENCH_DIR not set (use --dir or env BENCH_DIR)."; exit 1; }
[ -f "${SCRIPT}" ]    || { err "benchmark script not found: ${SCRIPT} (set SCRIPT=...)."; exit 1; }

CONFIG="${BENCH_DIR}/models/non-fused/config.json"
[ -f "${CONFIG}" ] || { err "Missing ${CONFIG}. Did the download finish?"; exit 1; }

# ---- Fusion-mode passthrough + output tag -----------------------------------
EXTRA_ARGS=()
TAG="${MODULE}"
if [ -n "${FUSION_VARIANT}" ]; then
  [ "${MODULE}" = "self_attn" ] || { err "FUSION_VARIANT requires MODULE=self_attn (got '${MODULE}')."; exit 1; }
  EXTRA_ARGS+=(--fusion-variant "${FUSION_VARIANT}")
  TAG="${MODULE}_fused${FUSION_VARIANT}"
  [ -n "${FUSION_SRC}" ] && { EXTRA_ARGS+=(--fusion-src "${FUSION_SRC}"); TAG="${TAG}_${FUSION_SRC}"; }
fi

# ---- Determine layer list ---------------------------------------------------
NUM_LAYERS="$(python3 -c "import json;print(json.load(open('${CONFIG}'))['num_hidden_layers'])")"
log "Model has ${NUM_LAYERS} decoder layers."

case "${MODE}" in
  all)      LAYERS="$(seq 0 $((NUM_LAYERS - 1)))" ;;
  explicit) LAYERS="${EXPLICIT_LAYERS}" ;;
  sample)
    # K evenly-spaced indices including first (0) and last (N-1).
    LAYERS="$(python3 -c "
n=${NUM_LAYERS}; k=min(${SAMPLE_COUNT}, n)
print(' '.join(str(round(i*(n-1)/(k-1))) for i in range(k)) if k>1 else '0')")" ;;
esac
log "Mode=${MODE}  module=${MODULE}  tag=${TAG}  layers: ${LAYERS}"
[ -n "${FUSION_VARIANT}" ] && log "FUSION mode: stock vs ${FUSION_VARIANT}${FUSION_SRC:+ (src=${FUSION_SRC})}"

mkdir -p "${OUT_DIR}"
MERGED="${OUT_DIR}/bench_all_layers_${TAG}.csv"
[ "${SKIP_EXISTING}" -eq 1 ] || rm -f "${MERGED}"

# ---- Run loop ---------------------------------------------------------------
done_n=0; fail_n=0
for L in ${LAYERS}; do
  LAYER_PATH="model.layers.${L}.${MODULE}"
  PER_LAYER_CSV="${OUT_DIR}/bench_layer${L}_${TAG}.csv"

  if [ "${SKIP_EXISTING}" -eq 1 ] && [ -f "${PER_LAYER_CSV}" ]; then
    log "skip layer ${L} (exists: ${PER_LAYER_CSV})"
    continue
  fi

  log "=== layer ${L}: ${LAYER_PATH} ==="
  rm -f benchmark_results.csv
  if python "${SCRIPT}" --dir "${BENCH_DIR}" --layer-path "${LAYER_PATH}" \
        ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
        2>&1 | tee "${OUT_DIR}/bench_layer${L}_${TAG}.log"; then
    if [ -f benchmark_results.csv ]; then
      mv benchmark_results.csv "${PER_LAYER_CSV}"
      # Merge with a leading `layer` column (header once, then data rows).
      if [ ! -f "${MERGED}" ]; then
        head -1 "${PER_LAYER_CSV}" | sed 's/^/layer,/' > "${MERGED}"
      fi
      tail -n +2 "${PER_LAYER_CSV}" | sed "s/^/${L},/" >> "${MERGED}"
      log "layer ${L} done -> ${PER_LAYER_CSV}"
      done_n=$((done_n + 1))
    else
      err "layer ${L}: no benchmark_results.csv produced (check log)."
      fail_n=$((fail_n + 1))
    fi
  else
    err "layer ${L}: benchmark run failed (check ${OUT_DIR}/bench_layer${L}_${TAG}.log)."
    fail_n=$((fail_n + 1))
  fi
done

log "Finished: ${done_n} ok, ${fail_n} failed."
log "Per-layer CSVs + logs: ${OUT_DIR}/"
log "Merged (with layer col): ${MERGED}"
