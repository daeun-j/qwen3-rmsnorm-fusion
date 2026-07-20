#!/usr/bin/env bash
# =============================================================================
# download_model.sh -- fetch Qwen3 weights from the HuggingFace Hub.
#
# Pipeline position (canonical ordering):
#   download_model -> baseline -> fuse(BF16) -> validate -> GPTQ W4A16
#                  -> SGLang serve -> benchmark + eval -> compare
#
# This script ONLY fetches weights; it does not run the model.
#
# Footprint: Qwen3-Coder-480B-A35B-Instruct is ~960 GB BF16 on disk (plan ~1 TB,
# more if you also keep the fused + GPTQ derivatives). Use fast NVMe scratch.
#
# Usage:
#   scripts/download_model.sh                 # target 480B model
#   scripts/download_model.sh --proxy         # dense proxy Qwen3-0.6B
#   scripts/download_model.sh --moe-proxy     # MoE proxy Qwen3-30B-A3B
#   scripts/download_model.sh --all           # 480B + both proxies
#   MODEL_DIR=/mnt/models scripts/download_model.sh
#   MODEL_ID=Qwen/Qwen3-0.6B scripts/download_model.sh   # download one explicit id
#
# Env (run_pipeline.sh passes MODEL_ID + MODEL_DIR):
#   MODEL_ID   single repo id to download (overrides --proxy/--all selection)
#   MODEL_DIR  storage root; each model lands at  <MODEL_DIR>/<repo-basename>
#   HF_TOKEN   HuggingFace token for gated/faster downloads
# =============================================================================
set -euo pipefail

# ---- Configuration ----------------------------------------------------------
TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen3-Coder-480B-A35B-Instruct}"
PROXY_DENSE_MODEL="${PROXY_DENSE_MODEL:-Qwen/Qwen3-0.6B}"
PROXY_MOE_MODEL="${PROXY_MOE_MODEL:-Qwen/Qwen3-30B-A3B}"

# Storage root (one subdir per model). MODEL_ROOT kept as a back-compat alias.
MODEL_DIR="${MODEL_DIR:-${MODEL_ROOT:-$HOME/models}}"

MIN_FREE_GIB_TARGET="${MIN_FREE_GIB_TARGET:-1024}"
MIN_FREE_GIB_PROXY="${MIN_FREE_GIB_PROXY:-80}"

# ---- Helpers ----------------------------------------------------------------
log() { printf '[download_model] %s\n' "$*"; }
err() { printf '[download_model][ERROR] %s\n' "$*" >&2; }

require_hf_cli() {
  if command -v hf >/dev/null 2>&1; then
    HF_DOWNLOAD=(hf download); HF_BIN="hf"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    HF_DOWNLOAD=(huggingface-cli download); HF_BIN="huggingface-cli"
  else
    err "Neither 'hf' nor 'huggingface-cli' found. Run scripts/setup_runtime.sh first."
    exit 1
  fi
  log "Using HF CLI: ${HF_BIN}"

  # hf_transfer is a speed optimization, not a requirement.
  if python -c "import hf_transfer" >/dev/null 2>&1; then
    export HF_HUB_ENABLE_HF_TRANSFER=1
  else
    err "hf_transfer not installed; downloads will be slow. (pip install hf_transfer)"
    export HF_HUB_ENABLE_HF_TRANSFER=0
  fi
}

free_gib() {
  local dir="$1"; mkdir -p "$dir"
  df -k "$dir" | awk 'NR==2 {printf "%d", $4/1024/1024}'
}

check_space() {
  local dir="$1" need="$2" have
  have="$(free_gib "$dir")"
  log "Free space at ${dir}: ${have} GiB (need >= ${need} GiB)"
  if [ "${have}" -lt "${need}" ]; then
    err "Insufficient disk space at ${dir}: have ${have} GiB, need ${need} GiB."
    err "Set MODEL_DIR to a larger volume or free up space."
    exit 1
  fi
}

download_one() {
  local repo="$1"
  # Land at <MODEL_DIR>/<repo-basename> -- this is what run_pipeline.sh expects
  # when it computes _dl_dir = "$(dirname BASELINE_DIR)/$(basename MODEL_ID)".
  local dest="${MODEL_DIR}/$(basename "${repo}")"
  log "Downloading ${repo} -> ${dest}"
  mkdir -p "${dest}"
  # IMPORTANT: do NOT pass extra positional patterns to `hf download`. Anything
  # after the repo id is treated as an explicit FILENAME, which both disables
  # --exclude ("Ignoring --exclude since filenames have being explicitly set")
  # and makes the CLI try to resolve a literal path like `original/*` -> 404
  # "File not found in repository". Qwen3 repos have no `original/` dir anyway,
  # so we just pull the full snapshot.
  "${HF_DOWNLOAD[@]}" "${repo}" --local-dir "${dest}" \
    || { err "Download failed for ${repo}"; exit 1; }
  log "Done: ${repo} -> ${dest}"
}

# ---- Argument parsing -------------------------------------------------------
MODE="target"   # target | proxy | moe-proxy | all
for arg in "$@"; do
  case "$arg" in
    --proxy)      MODE="proxy" ;;
    --moe-proxy)  MODE="moe-proxy" ;;
    --all)        MODE="all" ;;
    --target)     MODE="target" ;;
    -h|--help)    grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) err "Unknown argument: $arg"; exit 1 ;;
  esac
done

# ---- Main -------------------------------------------------------------------
require_hf_cli
log "Model storage root: ${MODEL_DIR}"

# An explicit MODEL_ID (as passed by run_pipeline.sh) overrides mode selection.
if [ -n "${MODEL_ID:-}" ]; then
  case "${MODEL_ID}" in
    *0.6B*|*1.7B*|*4B*) check_space "${MODEL_DIR}" "${MIN_FREE_GIB_PROXY}" ;;
    *30B*)              check_space "${MODEL_DIR}" "${MIN_FREE_GIB_PROXY}" ;;
    *)                  check_space "${MODEL_DIR}" "${MIN_FREE_GIB_TARGET}" ;;
  esac
  download_one "${MODEL_ID}"
  log "Download complete. Model under: ${MODEL_DIR}/$(basename "${MODEL_ID}")"
  exit 0
fi

case "${MODE}" in
  target)
    check_space "${MODEL_DIR}" "${MIN_FREE_GIB_TARGET}"
    download_one "${TARGET_MODEL}" ;;
  proxy)
    check_space "${MODEL_DIR}" "${MIN_FREE_GIB_PROXY}"
    download_one "${PROXY_DENSE_MODEL}" ;;
  moe-proxy)
    check_space "${MODEL_DIR}" "${MIN_FREE_GIB_PROXY}"
    download_one "${PROXY_MOE_MODEL}" ;;
  all)
    check_space "${MODEL_DIR}" "${MIN_FREE_GIB_TARGET}"
    download_one "${PROXY_DENSE_MODEL}"
    download_one "${PROXY_MOE_MODEL}"
    download_one "${TARGET_MODEL}" ;;
esac

log "All requested downloads complete. Models under: ${MODEL_DIR}"
