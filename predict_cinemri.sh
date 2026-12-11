#!/usr/bin/env bash
# Run MCVD inference over every CineMRI test case. Run from anywhere:
#   ./predict_cinemri.sh
# Requires src/mcvd-pytorch to exist: ./scripts/setup_mcvd.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$SCRIPT_DIR/.venv/bin/python"
# Needed so `ninja` (used to JIT-compile the mcvd-pytorch CUDA extensions) is
# found even when the venv isn't activated, e.g. under sbatch.
export PATH="$SCRIPT_DIR/.venv/bin:$PATH"

# ---------------------------------------------------------------------------
# Dataloading
# ---------------------------------------------------------------------------
## dir containing patches.h5
DATA_PATH=""
## dir containing <SPLIT>_cases.csv; the checkpoint's config.yml points at the
## training machine, so set it here
CASE_DIR=""
## val = the split MCVD uses as test_dataset; test = test_cases.csv
SPLIT="test"
NUM_WORKERS=14

# ---------------------------------------------------------------------------
# Run settings
# ---------------------------------------------------------------------------
CKPT=""
OUTPUT_DIR=""
BATCH_SIZE=8       # sampling batch; lower it if the GPU runs out of memory
SUBSAMPLE=200      # sampling steps per sample
SAMPLER=ddpm       # ddpm | ddim (same weights; ddim tolerates fewer steps)
PRECISION=fp32     # fp32 | bf16 | fp16 for the network forward pass
GPU=0              # CUDA_VISIBLE_DEVICES
SEED=1234
SAVE_GIF=true      # write a cond|real|pred filmstrip per case
LIMIT=0            # >0 restricts to the first N cases, for smoke tests

# ---------------------------------------------------------------------------

EXTRA_FLAGS=()
[ "$SAVE_GIF" = true ] && EXTRA_FLAGS+=(--save_gif)
[ "$LIMIT" -gt 0 ] && EXTRA_FLAGS+=(--limit "$LIMIT")

# predict_cinemri.py asks nvcc for g++-10 when JIT-compiling the mcvd-pytorch
# CUDA extensions (upfirdn2d, fused_bias_act). Where that compiler exists, leave
# it alone - the newer system g++ is not one CUDA 11.5 accepts. On the cluster,
# where g++-10 is missing, fall back to the system g++ as train_cinemri.sh does.
if ! command -v g++-10 >/dev/null; then
  export CC="${CC:-$(command -v gcc)}"
  export CXX="${CXX:-$(command -v g++)}"
fi

CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" "$SCRIPT_DIR/predict_cinemri.py" \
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
