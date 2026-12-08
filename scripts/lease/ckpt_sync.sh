#!/bin/bash
# Every 15 min: copy the run in training (exp/fa_*_s[12] without TRAINED) to Drive so that it can be resumed elsewhere.
# Each pass copies a snapshot (checkpoints named in checkpoint.list, i.e. completely written, as hard links, so pruning cannot break the copy; checkpoint.list, configs,
# pkl and train.log as copies). Newest checkpoint first, then list and configs (= resumable), then the other best checkpoints. rclone copy only (nothing is deleted on Drive).
# The per-run lock is shared with upload_queue.sh, so two rclones never write to one Drive folder (that can create duplicates).
#   tmux new -d -s ckptsync 'bash scripts/lease/ckpt_sync.sh > ~/joblogs/ckpt_sync.out 2>&1'      (one pass: ckpt_sync.sh --once)
export DATA=$HOME/persian_asr_data
REMOTE=gdrive:persian_asr; J=$HOME/joblogs; LOG=$J/ckpt_sync.log
T=$HOME/ckpt_stage; mkdir -p "$T"        # same disk as exp/ (hard links), outside joblogs (sync_logs.sh uploads that folder)
OPT=(--tpslimit 4 --retries 3 --drive-chunk-size 64M -q)
say() { echo "[ckptsync $(date '+%F %T')] $*" >> "$LOG"; }
pass() {
  local e r s ok t0 n
  for e in "$DATA"/exp/fa_*_s[12]; do
    r=$(basename "$e"); s=$T/$r
    { [ -f "$e/TRAINED" ] || [ -f "$e/UPLOAD_VERIFIED" ] || [ ! -f "$e/check/checkpoint.list" ]; } && continue
    (
      flock -n 9 || { say "$r: locked by the final upload"; exit; }
      [ -f "$e/TRAINED" ] && exit
      ok=1; t0=$(date +%s); rm -rf "${s:?}"; mkdir -p "$s/check"
      cp -p "$e/check/checkpoint.list" "$s/check/"
      for f in $(grep -o "checkpoint\.[0-9]*e[0-9]*s\.pt" "$s/check/checkpoint.list" | sort -u); do ln "$e/check/$f" "$s/check/" 2>/dev/null; done
      for f in "$e"/*.json "$e"/train.log "$e"/pkl; do [ -e "$f" ] && cp -rp "$f" "$s/"; done
      n=$(ls "$s"/check/checkpoint.*s.pt 2>/dev/null | sort | tail -1 | xargs -r basename)
      [ -n "$n" ] && { rclone copy "$s/check" "$REMOTE/exp/$r/check" --include "/$n" "${OPT[@]}" 2>> "$J/ckpt_sync.err" || ok=0; }
      rclone copy "$s" "$REMOTE/exp/$r" --exclude "checkpoint.*s.pt" "${OPT[@]}" 2>> "$J/ckpt_sync.err" || ok=0
      say "$r: resumable from ${n:-none}, ok=$ok, $(($(date +%s) - t0)) s"
      rclone copy "$s/check" "$REMOTE/exp/$r/check" --include "checkpoint.*s.pt" --transfers 4 "${OPT[@]}" 2>> "$J/ckpt_sync.err" || ok=0
      rm -rf "${s:?}"
      say "$r: pass complete (best-3 too), newest ${n:-none}, ok=$ok, $(($(date +%s) - t0)) s"
    ) 9> "$J/lock_$r"
  done
}
[ "${1:-}" = --once ] && { pass; exit; }
while true; do t=$(date +%s); pass; d=$((900 - $(date +%s) + t)); if [ $d -gt 5 ]; then sleep $d; else sleep 5; fi; done
