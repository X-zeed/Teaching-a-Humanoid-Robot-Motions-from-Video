#!/bin/bash
REPO=/mnt/c/Bill/Project/g1-video2motion
INIT=$REPO/third_party/whole_body_tracking/logs/rsl_rl/g1_flat/2026-09-18_09-24-10_PUSH-w1/model_29999.pt
cd $REPO/pipeline/mjwarp || exit 1
setsid ./watchdog.sh MW3 6000 8192 "$INIT" >> $REPO/experiments/watchdog_MW3.log 2>&1 < /dev/null &
disown
sleep 70
tail -2 $REPO/experiments/watchdog_MW3.log
echo "trainers: $(pgrep -fc 'train.py --policy')"
