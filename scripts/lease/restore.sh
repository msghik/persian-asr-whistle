#!/bin/bash
D=~/persian_asr_data; R=gdrive:persian_asr
O=(--fast-list --order-by size,descending --transfers 6 --checkers 8 --retries 10 --low-level-retries 50 --stats 60s --stats-one-line -v)
for p in p1 p2; do rclone copy $R $D "${O[@]}" --log-file ~/joblogs/restore_$p.log --filter-from "$(dirname "$0")/restore_$p.filter"; echo "$p rc=$? $(date)"; done
