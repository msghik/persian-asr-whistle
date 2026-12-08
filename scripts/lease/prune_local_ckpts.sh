#!/bin/bash
# Frees LOCAL disk only (never touches Drive): removes the numbered checkpoints and checkpoint.pt of seed runs that are uploaded
# (UPLOAD_VERIFIED) and scored (scoring upload ok=1), after checking the run's manifest (size + MD5) against Drive AGAIN now.
# best-3.pt, checkpoint.list, configs, hypotheses and scores stay.
REPO=$(cd "$(dirname "$0")/../.." && pwd); J=$HOME/joblogs
for e in "$HOME"/persian_asr_data/exp/fa_*_s[12]; do
  r=$(basename "$e")
  { [ -f "$e/UPLOAD_VERIFIED" ] && [ -f "$e/decode/scores_r2.json" ] && [ -f "$e/check/best-3.pt" ]; } || continue
  grep -qF "[upload_scoring] $r ok=1" "$J/score_queue.log" || continue
  ls "$e"/check/checkpoint.*pt >/dev/null 2>&1 || continue
  miss=0; for f in "$e"/check/checkpoint.*pt; do grep -qF "$r/check/$(basename "$f")" "$J/manifests/$r.manifest" || miss=1; done
  [ $miss = 0 ] || { echo "$r: kept (a local checkpoint is not in the manifest)"; continue; }
  if python3 "$REPO/scripts/colab/verify_upload.py" "$J/manifests/$r.manifest"; then rm "$e"/check/checkpoint.*pt && echo "$r: local checkpoints removed"
  else echo "$r: kept (Drive check failed)"; fi
done
df -h / | tail -1
