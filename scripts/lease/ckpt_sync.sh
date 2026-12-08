#!/bin/bash
# Every 15 min: copy the run in training (exp/fa_*_s[12] without TRAINED) to Drive so that it can be resumed elsewhere.
# Order: checkpoints first, then the checkpoint.list taken BEFORE them, configs, pkl, log. rclone copy only (nothing is deleted on Drive).
# The per-run lock is shared with upload_queue.sh, so two rclones never write to one Drive folder (that can create duplicates).
#   tmux new -d -s ckptsync 'bash scripts/lease/ckpt_sync.sh > ~/joblogs/ckpt_sync.out 2>&1'      (one pass: ckpt_sync.sh --once)
export DATA=$HOME/persian_asr_data
REMOTE=gdrive:persian_asr; J=$HOME/joblogs; LOG=$J/ckpt_sync.log; T=$J/ckpt_sync_stage; mkdir -p "$T"
OPT=(--tpslimit 4 --retries 3 --drive-chunk-size 64M -q)
say() { echo "[ckptsync $(date '+%F %T')] $*" >> "$LOG"; }
pass() {
  local e r ok t0
  for e in "$DATA"/exp/fa_*_s[12]; do
    r=$(basename "$e")
    { [ -f "$e/TRAINED" ] || [ -f "$e/UPLOAD_VERIFIED" ] || [ ! -f "$e/check/checkpoint.list" ]; } && continue
    (
      flock -n 9 || { say "$r: locked by the final upload"; exit; }
      [ -f "$e/TRAINED" ] && exit
      ok=1; t0=$(date +%s); rm -rf "${T:?}/$r"; mkdir -p "$T/$r"; cp -p "$e/check/checkpoint.list" "$T/$r/"
      rclone copy "$e/check" "$REMOTE/exp/$r/check" --include "checkpoint.*s.pt" --min-age 60s --transfers 4 "${OPT[@]}" 2>> "$J/ckpt_sync.err" || ok=0
      rclone copy "$T/$r" "$REMOTE/exp/$r/check" "${OPT[@]}" || ok=0
      rclone copy "$e" "$REMOTE/exp/$r" --exclude "check/**" --exclude "decode*/**" --exclude "log/**" --exclude "*.tmp" "${OPT[@]}" 2>> "$J/ckpt_sync.err" || ok=0
      say "$r: newest local $(ls -t "$e"/check/checkpoint.*s.pt 2>/dev/null | head -1 | xargs -r basename), ok=$ok (0 can mean that a checkpoint was pruned during the copy), $(($(date +%s) - t0)) s"
    ) 9> "$J/lock_$r"
  done
}
[ "${1:-}" = --once ] && { pass; exit; }
while true; do t=$(date +%s); pass; d=$((900 - $(date +%s) + t)); [ $d -gt 5 ] && sleep $d || sleep 5; done
