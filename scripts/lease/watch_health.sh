#!/bin/bash
# Returns when something needs attention: a new failure line, the GPU without a job for 10 min, a dead queue, or everything finished.
J=$HOME/joblogs
fails() { cat "$J/seed_queue.log" "$J/upload_queue.log" "$J/score_queue.log" 2>/dev/null | grep -cE "FAILED|NOT VERIFIED|rc=[1-9]|ok=0|skipping"; }
n0=$(fails); idle=0
while true; do
  sleep 60
  [ "$(fails)" -gt "$n0" ] && { echo "EVENT: failure line logged"; break; }
  trained=0; grep -q "QUEUE PASS DONE" "$J/seed_queue.log" && trained=1
  if [ $trained = 1 ]; then
    grep -q "ALL DONE" "$J/score_queue.log" && grep -q "ALL UPLOADS DONE" "$J/upload_queue.log" && { echo "EVENT: everything finished"; break; }
  else
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    if [ "$u" -lt 500 ]; then idle=$((idle + 1)); else idle=0; fi
    [ $idle -ge 10 ] && { echo "EVENT: GPU idle for 10 min while runs remain"; break; }
    tmux has-session -t seedq 2>/dev/null || { echo "EVENT: seedq is gone"; break; }
  fi
  grep -q "ALL UPLOADS DONE" "$J/upload_queue.log" || tmux has-session -t uploadq 2>/dev/null || { echo "EVENT: uploadq is gone"; break; }
  grep -q "ALL DONE" "$J/score_queue.log" || tmux has-session -t scoreq 2>/dev/null || { echo "EVENT: scoreq is gone"; break; }
done
date -u
for q in seed upload score; do echo "--- $q"; tail -4 "$J/${q}_queue.log"; done
