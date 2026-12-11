#!/usr/bin/env bash
# Run MCVD inference over every case of a CineMRI split. Run from anywhere, e.g.:
#   CKPT=experiments/cinemri/logs/best_checkpoint.pt DATA_PATH=/path/to/patches_dir \
#   CASE_DIR=data/labels/TrackRAD/thorax_only OUTPUT_DIR=experiments/cinemri/predictions \
#     ./scripts/predict_cinemri.sh
# Every setting below can be overridden the same way, via an environment variable.
# Requires src/mcvd-pytorch to exist: ./scripts/setup_mcvd.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$ROOT/.venv/bin/python"
# Needed so `ninja` (used to JIT-compile the mcvd-pytorch CUDA extensions) is
# found even when the venv isn't activated, e.g. under sbatch.
export PATH="$ROOT/.venv/bin:$PATH"

# ---------------------------------------------------------------------------
# Dataloading
# ---------------------------------------------------------------------------
## dir containing patches.h5
DATA_PATH="${DATA_PATH:?set DATA_PATH to the directory containing patches.h5}"
## dir containing <SPLIT>_cases.csv; the checkpoint's config.yml points at the
## training machine, so set it here
CASE_DIR="${CASE_DIR:?set CASE_DIR to the directory containing <split>_cases.csv}"
## val = the split MCVD uses as test_dataset; test = test_cases.csv
SPLIT="${SPLIT:-test}"
NUM_WORKERS="${NUM_WORKERS:-4}"

# ---------------------------------------------------------------------------
# Run settings
# ---------------------------------------------------------------------------
CKPT="${CKPT:?set CKPT to the checkpoint .pt (its config.yml must sit next to it)}"
OUTPUT_DIR="${OUTPUT_DIR:?set OUTPUT_DIR to where predictions.h5 should be written}"
BATCH_SIZE="${BATCH_SIZE:-8}"     # sampling batch; lower it if the GPU runs out of memory
SUBSAMPLE="${SUBSAMPLE:-200}"     # sampling steps per sample
SAMPLER="${SAMPLER:-ddpm}"        # ddpm | ddim (same weights; ddim tolerates fewer steps)
PRECISION="${PRECISION:-fp32}"    # fp32 | bf16 | fp16 for the network forward pass
GPU="${GPU:-0}"                   # CUDA_VISIBLE_DEVICES
SEED="${SEED:-1234}"
SAVE_GIF="${SAVE_GIF:-true}"      # write a cond|real|pred filmstrip per case
LIMIT="${LIMIT:-0}"               # >0 restricts to the first N cases, for smoke tests

# ---------------------------------------------------------------------------

EXTRA_FLAGS=()
[ "$SAVE_GIF" = true ] && EXTRA_FLAGS+=(--save_gif)
[ "$LIMIT" -gt 0 ] && EXTRA_FLAGS+=(--limit "$LIMIT")

# predict_cinemri.py asks nvcc for g++-10 when JIT-compiling the mcvd-pytorch
# CUDA extensions (upfirdn2d, fused_bias_act). Where that compiler exists, leave
# it alone - the newer system g++ is not one CUDA 11.5 accepts. Where g++-10 is
# missing, fall back to the system g++.
if ! command -v g++-10 >/dev/null; then
  export CC="${CC:-$(command -v gcc)}"
  export CXX="${CXX:-$(command -v g++)}"
fi

CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" "$ROOT/predict_cinemri.py" \
  --ckpt_path "$CKPT" \
  --data_path "$DATA_PATH" \
  --case_dir "$CASE_DIR" \
  --split "$SPLIT" \
  --output_dir "$OUTPUT_DIR" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --subsample "$SUBSAMPLE" \
  --sampler "$SAMPLER" \
  --precision "$PRECISION" \
  --seed "$SEED" \
  "${EXTRA_FLAGS[@]}"
