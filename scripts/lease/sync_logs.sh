#!/bin/bash
# Every 10 min: copy the job logs to Drive logs/lease/ (rclone copy: nothing is deleted on Drive).
#   tmux new -d -s logsync 'bash scripts/lease/sync_logs.sh'
while true; do
  rclone copy "$HOME/joblogs" gdrive:persian_asr/logs/lease --exclude "*.filter" --exclude "*.files" --tpslimit 4 -q
  sleep 600
done
