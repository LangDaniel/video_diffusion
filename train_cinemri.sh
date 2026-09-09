#!/usr/bin/env bash
# Launch MCVD training on the CineMRI dataset. Run from anywhere, e.g.:
#   ./train_cinemri.sh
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
## dir containing patches.h5 (and train/val_cases.csv, unless CASE_DIR is set)
DATA_PATH="/mnt/IML-Proj/public_datasets/TrackRAD2025/patches/thorax_size_224_temp_space_0d25_scale_0d5-99d5_to_0-1"
## where train/val_cases.csv live; "" = same as DATA_PATH. Passed via --config_mod below.
CASE_DIR="/home/iml/lang/Projects/video_diffusion/data/labels/TrackRAD/thorax_only/"
## DataLoader worker processes; raise until dataloading stops bottlenecking the GPU
NUM_WORKERS=4


# ---------------------------------------------------------------------------
# Run settings
# ---------------------------------------------------------------------------
CONFIG="$SCRIPT_DIR/configs/cinemri224_big.yml"   # lives here, not in the MCVD clone
EXP="$SCRIPT_DIR/experiments/cinemri_025"    # where checkpoints/logs/samples get written
GPU=0                                    # CUDA_VISIBLE_DEVICES
SEED=1234
COMMENT="CineMRI training"
RESUME_TRAINING=false                    # set true to resume from $EXP/logs

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Config overrides
# ---------------------------------------------------------------------------
# Applied on top of $CONFIG by main.py. Values whose counterpart in the yml is a
# string are assigned verbatim; anything else goes through eval(), so keys must
# already exist in the yml. Uncomment the optimization lines as needed.
CONFIG_MOD=(
  "data.case_dir=$CASE_DIR"
  "data.num_workers=$NUM_WORKERS"
)

RESUME_FLAG=()
if [ "$RESUME_TRAINING" = true ]; then
  RESUME_FLAG=(--resume_training)
fi

CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" "$SCRIPT_DIR/train_cinemri.py" \
  --config "$CONFIG" \
  --data_path "$DATA_PATH" \
  --exp "$EXP" \
  --seed "$SEED" \
  --comment "$COMMENT" \
  --ni \
  "${RESUME_FLAG[@]}" \
  --config_mod "${CONFIG_MOD[@]}"
