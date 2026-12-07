#!/bin/bash
# Uploads the seed runs to Drive, separately from training. One process, one rclone at a time (two rclones on one folder can create
# duplicate files on Drive). rclone COPY only. Finished runs first (size + MD5 check, then UPLOAD_VERIFIED); otherwise the
# checkpoints of the run in training, about every 15 min. Scoring outputs are uploaded by upload_scoring.sh, so decode/ is
# limited to ark.tar here (scoring writes into decode/ at the same time).
#   tmux new -d -s uploadq 'bash scripts/lease/upload_queue.sh > ~/joblogs/upload_queue.out 2>&1'
REPO=$(cd "$(dirname "$0")/../.." && pwd)
export DATA=$HOME/persian_asr_data
. "$REPO/scripts/colab/drive_io.sh"
RC+=(--drive-chunk-size 64M)
LOG=$HOME/joblogs/upload_queue.log; M=$HOME/joblogs/manifests; mkdir -p "$M"
say() { echo "[upload $(date '+%F %T')] $*" | tee -a "$LOG"; }

upload() {
  local r=$1 e=$DATA/exp/$1
  rc_retry copy "$e" "$REMOTE/exp/$r" --exclude "check/**" --exclude "decode*/**" --exclude "scoring_*" --exclude "*.tmp" --exclude TRAINED --transfers 4 || return 1
  rc_retry copy "$e/decode" "$REMOTE/exp/$r/decode" --include "*/ark.tar" --transfers 4 || return 1
  rc_retry copy "$e/check" "$REMOTE/exp/$r/check" --exclude checkpoint.pt --transfers 4 || return 1
  # checkpoint.pt is a byte copy of the newest numbered checkpoint: copy it inside Drive instead of sending 1 GB again
  local n; n=$(ls -t "$e"/check/checkpoint.*s.pt 2>/dev/null | head -1)
  if [ -n "$n" ] && cmp -s "$n" "$e/check/checkpoint.pt"; then
    rc_retry copyto "$REMOTE/exp/$r/check/$(basename "$n")" "$REMOTE/exp/$r/check/checkpoint.pt" || return 1
  else rc_retry copy "$e/check" "$REMOTE/exp/$r/check" --transfers 4 || return 1; fi
  manifest_run "$r" | awk -F'\t' '($1 !~ /\/decode[^\/]*\// || $1 ~ /\/ark\.tar$/) && $1 !~ /\/(TRAINED|scoring_[^\/]*)$/' > "$M/$r.manifest"
  python3 "$REPO/scripts/colab/verify_upload.py" "$M/$r.manifest" >> "$LOG" 2>&1
}

last=0
while true; do
  running=0; pgrep -f "seed_queue\.sh" >/dev/null && running=1      # read before the scan: a run finished after it is seen next pass
  bash "$REPO/scripts/lease/prune_local.sh" >> "$LOG" 2>&1
  todo=0; training=""
  for e in "$DATA"/exp/fa_*_s[12]; do
    r=$(basename "$e")
    [ -f "$e/UPLOAD_VERIFIED" ] && continue
    if [ -f "$e/TRAINED" ]; then
      todo=1; say "$r: uploading"
      if upload "$r"; then touch "$e/UPLOAD_VERIFIED"; say "$r: upload verified"; else say "$r: UPLOAD NOT VERIFIED, will retry"; fi
    elif [ -d "$e/check" ]; then training=$r; fi
  done
  [ $todo = 0 ] && [ $running = 0 ] && break
  if [ -n "$training" ] && [ $running = 1 ] && [ $(($(date +%s) - last)) -ge 900 ]; then
    rclone copy "$DATA/exp/$training/check" "$REMOTE/exp/$training/check" --exclude checkpoint.pt --min-age 60s --transfers 4 "${RC[@]}" --retries 2; last=$(date +%s)
  fi
  sleep 60
done
say "ALL UPLOADS DONE"
