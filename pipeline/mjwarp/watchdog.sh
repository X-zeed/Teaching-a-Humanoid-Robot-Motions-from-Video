#!/usr/bin/env bash
# Keep a MuJoCo Warp run going across the machine's habit of cutting out.
#
# This machine has hard-powered off four times under sustained GPU load - three on 2026-09-14 and
# once at 18:04 on 09-21, each logged as Kernel-Power 41 with no clean shutdown - and the cause has
# never been found. Checkpoints land every 100 iterations, so a crash costs minutes, but only if
# something restarts the run. On the Windows side m3_watchdog.ps1 did that for Isaac; this is the
# same job for the WSL side.
#
# Python's stdout to a file is block-buffered, which is why the log stopped 48 minutes before the
# machine actually died and the last iterations vanished. -u makes the log mean what it says.
#
#   ./watchdog.sh MW2 6000 8192
set -u

RUN_NAME="${1:-MW2}"
MAX_ITER="${2:-6000}"
NUM_ENVS="${3:-8192}"
# Used only when this run has no checkpoint of its own yet. Without it the first crash-free start
# would begin from random weights and quietly discard the warm start the run was launched for.
INIT_CKPT="${4:-}"

REPO=/mnt/c/Bill/Project/g1-video2motion
CODE="$REPO/pipeline/mjwarp"
PY="$HOME/mjx/bin/python"
POLICY="$REPO/experiments/final/PUSH_30k/policy.onnx"
MOTION="$REPO/data/npz/MOVE2g/MOVE2g.npz"
MODEL="$REPO/experiments/simcheck/mjcf/g1.xml"

newest_checkpoint() {
    # Most recently written, not highest-numbered. Each restart opens a fresh run directory whose
    # counter begins at zero again, so ranking by the number in the filename would keep sending the
    # run back to the previous attempt's last checkpoint and it would never get past it.
    find "$REPO/experiments/mjwarp" -maxdepth 2 -name "model_*.pt" -path "*_${RUN_NAME}/*" \
        -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -1 | cut -d' ' -f2-
}

attempt=0
while true; do
    attempt=$((attempt + 1))
    ckpt="$(newest_checkpoint)"
    resume=""
    if [ -n "$ckpt" ]; then
        iter="$(basename "$ckpt" .pt | sed 's/model_//')"
        if [ "$iter" -ge "$MAX_ITER" ]; then
            echo "$(date '+%F %T') $RUN_NAME reached $iter iterations - done"
            exit 0
        fi
        resume="--resume-from $ckpt"
        echo "$(date '+%F %T') attempt $attempt: resuming from $ckpt"
    elif [ -n "$INIT_CKPT" ]; then
        resume="--resume-from $INIT_CKPT"
        echo "$(date '+%F %T') attempt $attempt: starting from $INIT_CKPT"
    else
        echo "$(date '+%F %T') attempt $attempt: no checkpoint, starting fresh"
    fi

    log="$REPO/experiments/train_${RUN_NAME}-w${attempt}_$(date +%Y%m%d_%H%M%S).log"
    cd "$CODE" || exit 1
    "$PY" -u train.py \
        --policy "$POLICY" --motion "$MOTION" --model "$MODEL" \
        --run-name "$RUN_NAME" --num-envs "$NUM_ENVS" --max-iterations "$MAX_ITER" \
        $resume > "$log" 2>&1
    echo "$(date '+%F %T') training exited with $? - restarting in 30s"
    sleep 30
done
