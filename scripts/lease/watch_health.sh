#!/bin/bash
# Returns when something needs attention: a new failure line, GPU without a job for 10 min, less than 8 GB of disk, a dead queue,
# or everything finished. End markers count only after the last "=== restart" line of each log. LANES = number of scoring lanes.
J=$HOME/joblogs; LANES=${LANES:-2}
fails() { cat "$J/seed_queue.log" "$J/upload_queue.log" "$J/score_queue.log" | grep -cE "FAILED|NOT VERIFIED|WAITING|rc=[1-9]|ok=0|skipping"; }
marks() { awk -v m="$2" '/=== restart/{n=0} index($0,m){n++} END{print n+0}' "$1"; }
n0=$(fails); idle=0
while true; do
  sleep 60
  [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -lt 8 ] && { echo "EVENT: less than 8 GB of disk left"; break; }
  [ "$(fails)" -gt "$n0" ] && { echo "EVENT: failure line logged"; break; }
  trained=$(marks "$J/seed_queue.log" "QUEUE PASS DONE"); scored=$(marks "$J/score_queue.log" "ALL DONE"); up=$(marks "$J/upload_queue.log" "ALL UPLOADS DONE")
  [ "$trained" -ge 1 ] && [ "$scored" -ge "$LANES" ] && [ "$up" -ge 1 ] && { echo "EVENT: everything finished"; break; }
  if [ "$trained" -eq 0 ]; then
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    if [ "$u" -lt 500 ]; then idle=$((idle + 1)); else idle=0; fi
    [ $idle -ge 10 ] && { echo "EVENT: GPU idle for 10 min while runs remain"; break; }
    tmux has-session -t seedq 2>/dev/null || { echo "EVENT: seedq is gone"; break; }
  fi
  [ "$trained" -ge 1 ] || tmux has-session -t ckptsync 2>/dev/null || { echo "EVENT: ckptsync is gone"; break; }
  [ "$up" -ge 1 ] || tmux has-session -t uploadq 2>/dev/null || { echo "EVENT: uploadq is gone"; break; }
  [ "$scored" -ge "$LANES" ] || tmux ls 2>/dev/null | grep -q "^scoreq" || { echo "EVENT: scoring lanes are gone"; break; }
done
date -u; df -h / | tail -1
for q in seed upload score; do echo "--- $q"; tail -5 "$J/${q}_queue.log"; done
