#!/bin/bash
# Scores every seed run as soon as its log-probs are on disk (CPU; same decode_r2.py stage, grid 0.1-1.5 step 0.1, the 3-rise
# early stop on dev, test decoded at the dev-best weight), then uploads the outputs and checks them against Drive.
#   tmux new -d -s scoreq 'bash scripts/lease/score_queue.sh > ~/joblogs/score_queue.out 2>&1'
REPO=$(cd "$(dirname "$0")/../.." && pwd)
export DATA=$HOME/persian_asr_data PERSIAN_ASR_DATA=$HOME/persian_asr_data
LOG=$HOME/joblogs/score_queue.log
IDS=(fa_S2r_10h_bpe500_id_s1 fa_P1-lvow_10h_s1 fa_P1-lg2p_10h_s1 fa_S2r_10h_bpe500_id_s2 fa_P1-lvow_10h_s2 fa_P1-lg2p_10h_s2
     fa_S2r_1h_bpe500_id_s1 fa_P1-lvow_1h_s1 fa_S2r_1h_bpe500_id_s2 fa_P1-lvow_1h_s2)
[ $# -gt 0 ] && IDS=("$@")        # several lanes can run at once, each with its own runs (16 decoding jobs per lane)
for r in "${IDS[@]}"; do
  e=$DATA/exp/$r
  until [ -f "$e/TRAINED" ] || [ -f "$e/UPLOAD_VERIFIED" ] || [ -f "$e/decode/scores_r2.json" ]; do
    pgrep -f seed_queue.sh >/dev/null || { echo "[score $(date +%T)] queue not running and $r not ready; skipping" >> "$LOG"; continue 2; }
    sleep 60
  done
  csv=results/round2/results_r2_seed_$r.csv
  if [ ! -f "$e/decode/scores_r2.json" ]; then
    echo "[score $(date '+%F %T')] $r start" >> "$LOG"
    nice -n 5 bash "$REPO/scripts/lease/py.sh" scripts/round2/decode_r2.py --run-id "$r" --stage score --results "$csv" > "$HOME/joblogs/score_$r.log" 2>&1
    rc=$?; echo "[score $(date '+%F %T')] $r rc=$rc" >> "$LOG"
  fi
  grep -qF "[upload_scoring] $r ok=1" "$LOG" && continue
  [ -f "$e/decode/scores_r2.json" ] && bash "$REPO/scripts/lease/upload_scoring.sh" "$r" "$csv" >> "$LOG" 2>&1
done
echo "[score $(date '+%F %T')] ALL DONE (lane: ${IDS[*]})" >> "$LOG"
