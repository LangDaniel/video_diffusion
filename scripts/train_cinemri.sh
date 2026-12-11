#!/usr/bin/env bash
# Launch MCVD training on the CineMRI dataset. Run from anywhere, e.g.:
#   DATA_PATH=/path/to/patches_dir CASE_DIR=data/labels/TrackRAD/thorax_only \
#     ./scripts/train_cinemri.sh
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
## dir containing patches.h5 (and train/val_cases.csv, unless CASE_DIR is set)
DATA_PATH="${DATA_PATH:?set DATA_PATH to the directory containing patches.h5}"
## only set if train/val_cases.csv live elsewhere; "" = same as DATA_PATH
CASE_DIR="${CASE_DIR:-}"
## DataLoader worker processes; raise until dataloading stops bottlenecking the GPU
NUM_WORKERS="${NUM_WORKERS:-4}"

# ---------------------------------------------------------------------------
# Run settings
# ---------------------------------------------------------------------------
CONFIG="${CONFIG:-$ROOT/configs/cinemri224_big.yml}"   # lives here, not in the MCVD clone
EXP="${EXP:-$ROOT/experiments/cinemri}"                # where checkpoints/logs/samples get written
GPU="${GPU:-0}"                                        # CUDA_VISIBLE_DEVICES
SEED="${SEED:-1234}"
COMMENT="${COMMENT:-CineMRI training}"
RESUME_TRAINING="${RESUME_TRAINING:-false}"            # set true to resume from $EXP/logs

# ---------------------------------------------------------------------------
# Config overrides
# ---------------------------------------------------------------------------
# Applied on top of $CONFIG by main.py. Values whose counterpart in the yml is a
# string are assigned verbatim; anything else goes through eval(), so keys must
# already exist in the yml.
CONFIG_MOD=(
  "data.case_dir=$CASE_DIR"
  "data.num_workers=$NUM_WORKERS"
)

RESUME_FLAG=()
if [ "$RESUME_TRAINING" = true ]; then
  RESUME_FLAG=(--resume_training)
fi

# train_cinemri.py asks nvcc for g++-10 when JIT-compiling the mcvd-pytorch CUDA
# extensions (upfirdn2d, fused_bias_act). Where that compiler is missing, fall
# back to the system g++ instead.
if ! command -v g++-10 >/dev/null; then
  export CC="${CC:-$(command -v gcc)}"
  export CXX="${CXX:-$(command -v g++)}"
fi

CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" "$ROOT/train_cinemri.py" \
  --config "$CONFIG" \
  --data_path "$DATA_PATH" \
  --exp "$EXP" \
  --seed "$SEED" \
  --comment "$COMMENT" \
  --ni \
  "${RESUME_FLAG[@]}" \
  --config_mod "${CONFIG_MOD[@]}"
