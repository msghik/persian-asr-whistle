#!/usr/bin/env bash
# One GPU job on a Colab GPU runtime: restore -> train (resumes) -> log-probs -> sync -> DONE marker.
#   bash scripts/colab/gpu_job.sh RUN_ID -- <train.py args>
#   e.g. bash scripts/colab/gpu_job.sh fa_P1-lg2p_10h_s0 -- --system P1 --lexicon lg2p --lang fa --size 10h
# Runs vm_setup.sh itself (deps + CAT; TESTS=1 -> pytest on the GPU first). The VPS driver watches /content/logs/<RUN_ID>.status and stops the
# runtime as soon as it reads DONE or FAILED (a GPU runtime is never left idle).
#
# Drive layout / sync (user decision 2026-12-04):
#  - every 15 min and at the end: `rclone sync` of exp/<RUN_ID>/check/ ONLY (mirrors pruned checkpoints, so Drive
#    holds best-3 + latest), files younger than 60 s are skipped (a checkpoint being written is never uploaded);
#  - the rest of exp/<RUN_ID> (logs, run_info, decode arks) with `rclone copy` (never deletes).
#  Nothing else on Drive is written.
set -uo pipefail
RUN=$1; shift; [ "${1:-}" = "--" ] && shift
REPO=/content/persian-asr-whistle
export DATA=${PERSIAN_ASR_DATA:-/root/persian_asr_data}
REMOTE=gdrive:persian_asr
ST=/content/logs/$RUN.status
mkdir -p /content/logs "$DATA/exp/$RUN"
echo "RUNNING $(date +%FT%T)" > "$ST"
case "$RUN" in fa_*_*_*|bench_fa_*) ;; *) echo "FAILED bad run id" > "$ST"; exit 2;; esac

sync_run() {  # $1=final: also upload train.log (while training it grows during the upload -> "md5 hashes differ")
  local x=(--exclude "check/**" --exclude "**/lat/**"); [ "${1:-}" = final ] || x+=(--exclude "/train.log")
  rclone sync "$DATA/exp/$RUN/check" "$REMOTE/exp/$RUN/check" --min-age 60s --transfers 4 -q || echo "[sync] check/ failed rc=$?"
  rclone copy "$DATA/exp/$RUN" "$REMOTE/exp/$RUN" "${x[@]}" --transfers 8 -q || echo "[sync] copy failed rc=$?"
  echo "[sync] $(date +%T) done"
}

t0=$(date +%s)
bash "$REPO/scripts/colab/vm_setup.sh" none > /content/logs/setup.log 2>&1 || { echo "FAILED vm_setup (see /content/logs/setup.log)" > "$ST"; tail -20 /content/logs/setup.log; exit 4; }
tail -2 /content/logs/setup.log
if [ "${TESTS:-0}" = 1 ]; then
  (cd "$REPO" && python3 -m pytest -q tests 2>&1 | tail -5) | tee /content/logs/pytest_gpu.log
  grep -q ' failed\|error' /content/logs/pytest_gpu.log && { echo "FAILED tests" > "$ST"; exit 5; }
fi
# resume state + data needed for training (features: prep/fa/feats shards; scps point to $DATA)
rclone copy "$REMOTE/exp/$RUN" "$DATA/exp/$RUN" --exclude "**/lat/**" --transfers 8 -q
for s in prep/fa lexicon tok init pretrained/whistle-small; do
  rclone copy "$REMOTE/$s" "$DATA/$s" --transfers 16 --checkers 32 -q
done
echo "[job] restored in $(( $(date +%s) - t0 )) s; checkpoints: $(ls $DATA/exp/$RUN/check 2>/dev/null | tr '\n' ' ')"

( while sleep 900; do sync_run; done ) &
SYNC_PID=$!
trap 'kill $SYNC_PID 2>/dev/null' EXIT

cd "$REPO"
python3 -c "import torch; assert torch.cuda.is_available(); print('[job] GPU', torch.cuda.get_device_name(0))" || { echo "FAILED no GPU" > "$ST"; exit 3; }
python3 scripts/train.py "$@"; rc=$?
if [ $rc -eq 0 ] && [[ "$RUN" != bench_* ]]; then
  python3 scripts/round2/decode_r2.py --run-id "$RUN" --stage logprobs; rc=$?
fi
kill $SYNC_PID 2>/dev/null; wait $SYNC_PID 2>/dev/null
sync_run final
# final check/ sync without the age filter, so the last checkpoint and best-3.pt are on Drive
rclone sync "$DATA/exp/$RUN/check" "$REMOTE/exp/$RUN/check" --transfers 4 -q
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader || true
if [ $rc -eq 0 ]; then echo "DONE $(date +%FT%T) wall_s=$(( $(date +%s) - t0 ))" > "$ST"
else echo "FAILED rc=$rc $(date +%FT%T)" > "$ST"; fi
rclone copy /content/logs "$REMOTE/logs/colab" --include "$RUN*" -q || true
