#!/usr/bin/env bash
# M1 - convert GMR pickles to the CSV layout BeyondMimic expects.
# Usage:  bash pipeline/m1_pkl_to_csv.sh MOVE2
set -euo pipefail

CLIP="${1:-MOVE2}"
PROJ="/mnt/c/Bill/Project/g1-video2motion"
DIR="$PROJ/data/retargeted/$CLIP"

# shellcheck disable=SC1091
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate gmr
cd "$HOME/GMR"

python scripts/batch_gmr_pkl_to_csv.py --folder "$DIR" "${@:2}"
