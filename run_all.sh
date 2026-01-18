#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash run_all.sh [N=200] [MAX_FRAMES=200] [TRAIN_MODEL=mlp_torch] [ESM2_MODEL=esm2_t12_35M_UR50D] [DEVICE=cuda]

N=${1:-200}
MAX_FRAMES=${2:-200}
TRAIN_MODEL=${3:-mlp_torch}
ESM2_MODEL=${4:-esm2_t12_35M_UR50D}
DEVICE=${5:-cuda}

python scripts/download_mdcath_subset.py --n "$N" --out data/raw/mdcath
python scripts/build_feature_cache.py --raw data/raw/mdcath --out data/processed/features_demo.npz --max_frames "$MAX_FRAMES"
python scripts/build_esm2_cache.py --features data/processed/features_demo.npz --out data/processed/esm2_demo.npz --model_name "$ESM2_MODEL" --device "$DEVICE"

python train.py \
  --features data/processed/features_demo.npz \
  --esm2 data/processed/esm2_demo.npz \
  --model "$TRAIN_MODEL" \
  --compare esm2,esm2+dyn,aa_static,dyn,aa+dyn

python live_demo.py \
  --features data/processed/features_demo.npz \
  --esm2 data/processed/esm2_demo.npz \
  --mode esm2+dyn \
  --model ridge

echo "All done. Check outputs/ and outputs/live/"
