#!/usr/bin/env bash
# M1 - retarget a GVHMR result to the Unitree G1 (29 dof) with GMR.
# Runs inside WSL. Usage:  bash pipeline/m1_retarget.sh MOVE2
set -euo pipefail

CLIP="${1:-MOVE2}"
ROBOT="${ROBOT:-unitree_g1}"
PROJ="/mnt/c/Bill/Project/g1-video2motion"
GMR_DIR="$HOME/GMR"

PRED="$PROJ/data/gvhmr/$CLIP/hmr4d_results.pt"
OUT_DIR="$PROJ/data/retargeted/$CLIP"
OUT_PKL="$OUT_DIR/${ROBOT}_${CLIP}.pkl"

[ -f "$PRED" ] || { echo "missing GVHMR result: $PRED" >&2; exit 1; }
[ -f "$GMR_DIR/assets/body_models/smplx/SMPLX_NEUTRAL.npz" ] || {
    echo "missing SMPL-X body model in $GMR_DIR/assets/body_models/smplx/" >&2; exit 1; }

mkdir -p "$OUT_DIR"

# shellcheck disable=SC1091
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate gmr
cd "$GMR_DIR"

python scripts/gvhmr_to_robot.py \
    --gvhmr_pred_file "$PRED" \
    --robot "$ROBOT" \
    --save_path "$OUT_PKL" \
    "${@:2}"

echo "wrote $OUT_PKL"
