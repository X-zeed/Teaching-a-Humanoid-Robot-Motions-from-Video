#!/usr/bin/env bash
# Build a side-by-side of the source video and the trained policy's playback.
# Runs in WSL (ffmpeg lives there).
#
#   bash pipeline/compare_playback.sh <clip> <policy_video.mp4>
set -euo pipefail

CLIP="${1:-MOVE2}"
POLICY="${2:?pass the policy playback mp4}"
PROJ="/mnt/c/Bill/Project/g1-video2motion"
SRC="$PROJ/data/raw/Move2.mp4"
OUT_DIR="$PROJ/experiments/compare"
OUT="$OUT_DIR/${CLIP}_source_vs_policy.mp4"

[ -f "$SRC" ]    || { echo "missing source video: $SRC" >&2; exit 1; }
[ -f "$POLICY" ] || { echo "missing policy video: $POLICY" >&2; exit 1; }
mkdir -p "$OUT_DIR"

# The source is 30 fps and the policy playback 50 fps; hstack needs one rate, so both are
# resampled to 30. Their durations already match within ~0.05 s, so they stay in sync.
ffmpeg -y -loglevel error \
  -i "$SRC" -i "$POLICY" \
  -filter_complex "\
    [0:v]fps=30,scale=-2:720,setsar=1,drawtext=text='source video':x=20:y=20:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.5:boxborderw=8[a]; \
    [1:v]fps=30,scale=-2:720,setsar=1,drawtext=text='trained policy':x=20:y=20:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.5:boxborderw=8[b]; \
    [a][b]hstack=inputs=2[v]" \
  -map "[v]" -an -c:v libx264 -pix_fmt yuv420p -crf 20 "$OUT"

echo "wrote $OUT"
