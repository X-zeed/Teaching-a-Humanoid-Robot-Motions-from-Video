#!/bin/bash
# Launch MW4 through the watchdog, warm-started from MW3's best checkpoint.
#
# Written as a file rather than passed to `wsl bash -lc` because pkill patterns inside such a
# command match the command's own shell: `pkill -f watchdog.sh` killed the very shell that was
# about to start the watchdog, twice.
REPO=/mnt/c/Bill/Project/g1-video2motion
INIT=$REPO/experiments/mjwarp/2026-09-22_09-24-26_MW3/model_4500.pt
cd $REPO/pipeline/mjwarp || exit 1
setsid ./watchdog.sh MW4 6000 8192 "$INIT" >> $REPO/experiments/watchdog_MW4.log 2>&1 < /dev/null &
disown
sleep 70
tail -2 $REPO/experiments/watchdog_MW4.log
echo "trainers: $(pgrep -fc 'train.p[y] --policy')"
