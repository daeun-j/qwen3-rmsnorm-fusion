#!/usr/bin/env bash
# =============================================================================
# setup_runtime.sh
#
# Create a Python venv and install the full runtime for the Qwen3 RMSNorm
# fusion + GPTQ W4A16 + SGLang serving pipeline, then build this repo's custom
# CUDA extension (the rms_denominator V1/V3 kernels used by the HF-runtime
# fused path and offline benchmarking).
#
# Pipeline position: run this FIRST, before download_model / fuse / quant /
# serve / bench / eval.
#
# Hardware / version assumptions (mark and adjust per cluster):
#   * Targets NVIDIA H100 / B200 (Hopper / Blackwell). The dev machine is a Mac
#     without an NVIDIA GPU, so do NOT run this locally -- run on the GPU node.
#   * CUDA toolkit assumed present on the node (nvcc on PATH) for building the
#     extension via setup.py. CUDA_WHEEL_INDEX selects the matching torch wheel.
#   * Python 3.10+.
#
# Usage:
#   scripts/setup_runtime.sh                 # default: cu124 torch wheel
#   CUDA_WHEEL_INDEX=cu121 scripts/setup_runtime.sh
#   VENV_DIR=/opt/venvs/qwen scripts/setup_runtime.sh
#   SKIP_EXT_BUILD=1 scripts/setup_runtime.sh   # skip CUDA ext (e.g. CPU box)
# =============================================================================
set -euo pipefail

# ---- Configuration ----------------------------------------------------------
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

# torch CUDA wheel index. cu124 pairs with recent H100/B200-capable wheels.
# For Blackwell (B200, sm_100) prefer a torch build with CUDA 12.4+; bump this
# to the matching index (e.g. cu126/cu128) per your driver.
CUDA_WHEEL_INDEX="${CUDA_WHEEL_INDEX:-cu124}"
TORCH_INDEX_URL="https://download.pytorch.org/whl/${CUDA_WHEEL_INDEX}"

SKIP_EXT_BUILD="${SKIP_EXT_BUILD:-0}"

log() { printf '[setup_runtime] %s\n' "$*"; }
err() { printf '[setup_runtime][ERROR] %s\n' "$*" >&2; }

# ---- Create / activate venv -------------------------------------------------
if [ ! -d "${VENV_DIR}" ]; then
  log "Creating venv at ${VENV_DIR}"
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
else
  log "Reusing existing venv at ${VENV_DIR}"
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

log "Upgrading pip / setuptools / wheel"
python -m pip install --upgrade pip setuptools wheel

# ---- Install torch (CUDA wheel) --------------------------------------------
log "Installing torch from ${TORCH_INDEX_URL}"
python -m pip install --index-url "${TORCH_INDEX_URL}" torch

# ---- Install core HF + serving + quant + eval stack -------------------------
# Versions left unpinned to track stable releases; pin per-cluster for repro.
log "Installing transformers / accelerate / safetensors / quant / serving / eval"
python -m pip install \
  "transformers>=4.51" \
  accelerate \
  safetensors \
  llmcompressor \
  sglang \
  hf_transfer \
  "huggingface_hub[cli]" \
  lm-eval \
  datasets \
  sentencepiece \
  protobuf

# ---- Build this repo's custom CUDA extension --------------------------------
# The rms_denominator V1 (256t) / V3 (512t Welford) kernels are compiled here
# via setup.py. Only needed for the HF-runtime fused path + offline bench;
# stock SGLang serving of the fused checkpoint needs NO custom kernel.
if [ "${SKIP_EXT_BUILD}" = "1" ]; then
  log "SKIP_EXT_BUILD=1 -> skipping CUDA extension build."
elif [ ! -f "${REPO_ROOT}/setup.py" ]; then
  err "No setup.py at ${REPO_ROOT}; skipping CUDA extension build."
  err "(Set SKIP_EXT_BUILD=1 to silence this on a CPU-only box.)"
elif ! command -v nvcc >/dev/null 2>&1; then
  err "nvcc not found on PATH; cannot build CUDA extension."
  err "Install the CUDA toolkit on the GPU node, or set SKIP_EXT_BUILD=1."
  exit 1
else
  log "Building CUDA extension via setup.py (this requires nvcc + a GPU arch)"
  # --no-build-isolation: setup.py imports torch.utils.cpp_extension at top level.
  # PEP 517 build isolation spins up a fresh /tmp/pip-build-env without torch,
  # causing "ModuleNotFoundError: No module named 'torch'". We already installed
  # torch into this venv above, so reuse it directly. (ninja speeds up nvcc.)
  python -m pip install ninja
  ( cd "${REPO_ROOT}" && python -m pip install -e . --no-build-isolation )
fi

log "Runtime setup complete. Activate with:  source ${VENV_DIR}/bin/activate"
