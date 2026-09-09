#!/usr/bin/env bash
# Launch MCVD training on the CineMRI dataset. Run from anywhere, e.g.:
#   ./train_cinemri.sh
# Requires src/mcvd-pytorch to exist: ./scripts/setup_mcvd.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$SCRIPT_DIR/.venv/bin/python"

# ---------------------------------------------------------------------------
# Dataloading
# ---------------------------------------------------------------------------
DATA_PATH="/mnt/IML-Proj/public_datasets/TrackRAD2025/patches/thorax_size_224_temp_space_0d25_scale_0d5-99d5_to_0-1"   # dir containing patches.h5 (and train/val_cases.csv, unless CASE_DIR is set)
CASE_DIR="/home/iml/lang/Projects/video_diffusion/data/labels/TrackRAD/thorax_only/"                         # only set if train/val_cases.csv live elsewhere; "" = same as DATA_PATH
NUM_WORKERS=4                       # DataLoader worker processes; raise until dataloading stops bottlenecking the GPU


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

## ---------------------------------------------------------------------------
## Optimization
## ---------------------------------------------------------------------------
#BATCH_SIZE=8       # config_mod'd from configs/cinemri224_big.yml; lower if you hit CUDA OOM at 224x224
#LR=0.0002
#WARMUP=2000        # linear LR warmup steps
#GRAD_CLIP=1.0
#
#CONFIG_MOD=(
#  "training.batch_size=$BATCH_SIZE"
#  "optim.lr=$LR"
#  "optim.warmup=$WARMUP"
#  "optim.grad_clip=$GRAD_CLIP"
#  "data.num_workers=$NUM_WORKERS"
#  "data.case_dir=$CASE_DIR"
#)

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
  "${RESUME_FLAG[@]}"
#  --config_mod "${CONFIG_MOD[@]}"
