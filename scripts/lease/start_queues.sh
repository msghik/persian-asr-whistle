#!/bin/bash
# (Re)start training, uploads and three scoring lanes in tmux. Finished runs are skipped by their markers.
# Then: LANES=3 bash scripts/lease/watch_health.sh
W=$(cd "$(dirname "$0")/../.." && pwd); J=$HOME/joblogs
tmux ls 2>/dev/null | grep -E "^(seedq|uploadq|scoreq)" && { echo "queues are already running"; exit 1; }
for q in seed upload score; do echo "=== restart $(date '+%F %T')" >> "$J/${q}_queue.log"; done
tmux new -d -s seedq "bash $W/scripts/lease/seed_queue.sh > $J/seed_queue.out 2>&1"; sleep 2
tmux new -d -s uploadq "bash $W/scripts/lease/upload_queue.sh > $J/upload_queue.out 2>&1"
tmux new -d -s scoreq1 "bash $W/scripts/lease/score_queue.sh fa_S2r_1h_bpe500_id_s1 > $J/score_queue1.out 2>&1"
tmux new -d -s scoreq2 "bash $W/scripts/lease/score_queue.sh fa_S2r_1h_bpe500_id_s2 > $J/score_queue2.out 2>&1"
tmux new -d -s scoreq3 "bash $W/scripts/lease/score_queue.sh fa_P1-lvow_1h_s1 fa_P1-lvow_1h_s2 > $J/score_queue3.out 2>&1"
tmux ls
