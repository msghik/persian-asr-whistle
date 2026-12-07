#!/bin/bash
# One line per event: P0 scoring result/failure, seed-queue and score-queue log lines (start/fail/verified/done).
L=$HOME/joblogs; seen_p0=0
touch $L/seed_queue.log $L/score_queue.log
tail -n 0 -F $L/seed_queue.log $L/score_queue.log 2>/dev/null | grep --line-buffered -E "FAILED|NOT VERIFIED|verified|QUEUE PASS DONE|ALL DONE|rc=|ok=|skipping|start" &
while true; do
  if [ $seen_p0 = 0 ] && grep -q '^SCORE rc=' $L/score_p0.log; then grep '^SCORE rc=' $L/score_p0.log; seen_p0=1; fi
  if [ $seen_p0 = 0 ] && grep -qE "Traceback|Error" $L/score_p0.log; then echo "P0 scoring log shows an error"; seen_p0=1; fi
  sleep 30
done
