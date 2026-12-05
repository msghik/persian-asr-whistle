#!/usr/bin/env bash
# One GPU job on a Colab GPU runtime.
#   bash scripts/colab/gpu_job.sh RUN_ID -- <train.py args>      train (resumes) -> log-probs -> upload -> DONE
#   bash scripts/colab/gpu_job.sh JOB_ID --decode-only            no training: runs the lines of
#        scripts/colab/jobs/JOB_ID.txt, each "RUN_ID|<decode_r2.py args>" (log-probs of an existing run), -> upload
#   bash scripts/colab/gpu_job.sh JOB_ID --upload-only            redo the final upload (the VPS driver retries this
#        when the files on Drive do not match the manifest); status in /content/logs/JOB_ID.upload.status
# Runs vm_setup.sh itself (deps + CAT; TESTS=1 -> pytest on the GPU first). The VPS driver watches
# /content/logs/<JOB_ID>.status, checks the uploaded files against /content/logs/<JOB_ID>.manifest, and only then
# stops the runtime (a GPU runtime is never left idle).
#
# Drive layout / sync (user decisions 2026-12-04 and 2026-12-05):
#  - every 15 min: `rclone sync` of exp/<RUN_ID>/check/ ONLY (mirrors pruned checkpoints, so Drive holds best-3 +
#    latest; files younger than 60 s are skipped), and `rclone copy` of the rest of exp/<RUN_ID> without the live
#    train.log; at the end everything again (train.log included, check/ without the age filter);
#  - log-prob shards are uploaded packed (decode*/<set>/ark.tar), never lattices; rclone with --tpslimit 8, retries
#    and backoff (drive_io.sh). Nothing else on Drive is written.
set -uo pipefail
JOB=$1; shift
MODE=train
case "${1:-}" in --decode-only) MODE=decode; shift ;; --upload-only) MODE=upload; shift ;; esac
[ "${1:-}" = "--" ] && shift
REPO=/content/persian-asr-whistle
export DATA=${PERSIAN_ASR_DATA:-/root/persian_asr_data}
. "$REPO/scripts/colab/drive_io.sh"
mkdir -p /content/logs
ST=/content/logs/$JOB.status; [ $MODE = upload ] && ST=/content/logs/$JOB.upload.status
echo "RUNNING $(date +%FT%T)" > "$ST"
case "$JOB" in fa_*_*_*|bench_fa_*) ;; *) echo "FAILED bad job id" > "$ST"; exit 2 ;; esac
# round-1 run_info.json files name /home/cc/persian_asr_data/... paths
[ -e /home/cc/persian_asr_data ] || { mkdir -p /home/cc && ln -sfn "$DATA" /home/cc/persian_asr_data; }

# runs touched by this job (restored, uploaded, listed in the manifest)
RUNS_F=/content/logs/$JOB.runs
SPEC=$REPO/scripts/colab/jobs/$JOB.txt
if [ $MODE = decode ]; then
  [ -f "$SPEC" ] || { echo "FAILED no $SPEC" > "$ST"; exit 2; }
  grep -v '^#' "$SPEC" | grep . | cut -d'|' -f1 | sort -u > "$RUNS_F"
elif [ $MODE = train ]; then
  echo "$JOB" > "$RUNS_F"
fi
mapfile -t RUNS < "$RUNS_F"
[ -f "$SPEC" ] && [ $MODE = upload ] && MODE_WAS=decode || MODE_WAS=train

final_upload() {  # pack, upload, manifest; returns non-zero if any upload failed after the retries
  local r e ok=0
  : > "/content/logs/$JOB.manifest.tmp"
  for r in "${RUNS[@]}"; do
    e=$DATA/exp/$r
    pack_arks "$e"
    # check/ is mirrored only by a training job (a decode-only job never deletes anything on Drive)
    if [ $MODE != decode ] && [ $MODE_WAS != decode ] && [ -d "$e/check" ]; then
      rc_retry sync "$e/check" "$REMOTE/exp/$r/check" --transfers 4 || ok=1
    fi
    rc_retry copy "$e" "$REMOTE/exp/$r" "${EXP_EXCLUDES[@]}" --transfers 4 || ok=1
    manifest_run "$r" >> "/content/logs/$JOB.manifest.tmp"
  done
  mv "/content/logs/$JOB.manifest.tmp" "/content/logs/$JOB.manifest"
  echo "[job] $(date +%T) upload done (rc=$ok); manifest $(wc -l < /content/logs/$JOB.manifest) files"
  return $ok
}

if [ $MODE = upload ]; then
  if final_upload; then echo "UPLOADED $(date +%FT%T)" > "$ST"; else echo "FAILED upload $(date +%FT%T)" > "$ST"; fi
  exit 0
fi

t0=$(date +%s)
bash "$REPO/scripts/colab/vm_setup.sh" none > /content/logs/setup.log 2>&1 || { echo "FAILED vm_setup (see /content/logs/setup.log)" > "$ST"; tail -20 /content/logs/setup.log; exit 4; }
tail -2 /content/logs/setup.log
if [ "${TESTS:-0}" = 1 ]; then
  (cd "$REPO" && python3 -m pytest -q tests 2>&1 | tail -5) | tee /content/logs/pytest_gpu.log
  grep -q ' failed\|error' /content/logs/pytest_gpu.log && { echo "FAILED tests" > "$ST"; exit 5; }
fi
# resume state + data (features: prep/fa feats shards; scps point to $DATA)
for r in "${RUNS[@]}"; do
  rc_retry copy "$REMOTE/exp/$r" "$DATA/exp/$r" --exclude "**/lat/**" --transfers 8 2>/dev/null || true
  mkdir -p "$DATA/exp/$r"
done
for s in prep/fa lexicon tok init pretrained/whistle-small; do
  rc_retry copy "$REMOTE/$s" "$DATA/$s" --transfers 16 --checkers 32
done
echo "[job] restored in $(( $(date +%s) - t0 )) s; runs: ${RUNS[*]}"

cd "$REPO"
python3 -c "import torch; assert torch.cuda.is_available(); print('[job] GPU', torch.cuda.get_device_name(0))" || { echo "FAILED no GPU" > "$ST"; exit 3; }
rc=0
if [ $MODE = train ]; then
  e=$DATA/exp/$JOB
  ( while sleep 900; do
      rc_retry sync "$e/check" "$REMOTE/exp/$JOB/check" --min-age 60s --transfers 4 || true
      rc_retry copy "$e" "$REMOTE/exp/$JOB" "${EXP_EXCLUDES[@]}" --exclude "/train.log" --transfers 4 || true
      echo "[sync] $(date +%T) done"
    done ) &
  SYNC_PID=$!
  trap 'kill $SYNC_PID 2>/dev/null' EXIT
  python3 scripts/train.py "$@"; rc=$?
  if [ $rc -eq 0 ] && [[ "$JOB" != bench_* ]]; then
    python3 scripts/round2/decode_r2.py --run-id "$JOB" --stage logprobs; rc=$?
  fi
  kill $SYNC_PID 2>/dev/null; wait $SYNC_PID 2>/dev/null
else
  while IFS='|' read -r r args; do
    { [ -z "$r" ] || [[ "$r" == \#* ]]; } && continue
    echo "[job] $(date +%T) $r: decode_r2.py --run-id $r --stage logprobs $args"
    # shellcheck disable=SC2086
    python3 scripts/round2/decode_r2.py --run-id "$r" --stage logprobs $args || rc=$?
  done < "$SPEC"
fi
final_upload || echo "[job] upload incomplete; the driver will retry (--upload-only)"
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader || true
if [ $rc -eq 0 ]; then echo "DONE $(date +%FT%T) wall_s=$(( $(date +%s) - t0 ))" > "$ST"
else echo "FAILED rc=$rc $(date +%FT%T)" > "$ST"; fi
rc_retry copy /content/logs "$REMOTE/logs/colab" --include "$JOB*" || true
