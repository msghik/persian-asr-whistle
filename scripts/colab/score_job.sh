#!/usr/bin/env bash
# CPU runtime: D9 scoring of finished runs (scripts/round2/decode_r2.py --stage score|per), packed upload.
#   bash scripts/colab/score_job.sh JOB_ID "RUN_ID|score" "RUN_ID|per --tag step0 --sets dev" ...
# Per run: restore exp/<run> (no checkpoints, no lattices; log-probs as ark.tar or shards) -> decode_r2 -> pack the
# decode outputs (hyps, fst logs; no lattices, no log-probs) into exp/<run>/scoring_r2_<stage>.tar -> upload that tar
# plus the small score JSONs -> manifest /content/logs/JOB_ID.manifest (checked from the VPS: verify_upload.py).
# Status lines: /content/logs/JOB_ID.status (one "RUN STAGE OK|FAILED" line per item, then DONE).
# Results rows accumulate in the repo copy on the VM (results/round2/results_r2.csv), also copied to
# /content/logs/results_r2.csv and Drive results/round2/results_r2.csv.
set -uo pipefail
JOB=$1; shift
REPO=/content/persian-asr-whistle
export DATA=${PERSIAN_ASR_DATA:-/root/persian_asr_data}
. "$REPO/scripts/colab/drive_io.sh"
mkdir -p /content/logs
ST=/content/logs/$JOB.status
echo "RUNNING $(date +%FT%T)" > "$ST"
[ -e /home/cc/persian_asr_data ] || { mkdir -p /home/cc && ln -sfn "$DATA" /home/cc/persian_asr_data; }

if [ ! -f /content/.score_setup_done ]; then
  t0=$(date +%s)
  bash "$REPO/scripts/colab/vm_setup.sh" lm/fa_clean tok graph/r2 lexicon cat_ws > /content/logs/score_setup.log 2>&1 ||
    { echo "FAILED vm_setup" >> "$ST"; tail -20 /content/logs/score_setup.log; exit 4; }
  rc_retry copy "$REMOTE/prep/fa" "$DATA/prep/fa" --include "/dev/text" --include "/test/text" --include "/dev_1h/text"
  bash "$REPO/scripts/colab/build_kaldi_colab.sh" >> /content/logs/score_setup.log 2>&1 ||
    { echo "FAILED kaldi" >> "$ST"; tail -20 /content/logs/score_setup.log; exit 4; }
  touch /content/.score_setup_done
  echo "[score] setup in $(( $(date +%s) - t0 )) s"
fi
# the results csv on Drive is the cumulative one: start from it so rows of earlier jobs are kept
rc_retry copy "$REMOTE/results/round2" "$REPO/results/round2" --include "/results_r2.csv" || true

cd "$REPO"
: > "/content/logs/$JOB.manifest.tmp"
for spec in "$@"; do
  RUN=${spec%%|*}; ARGS=${spec#*|}; STAGE=${ARGS%% *}
  e=$DATA/exp/$RUN
  t0=$(date +%s)
  rc_retry copy "$REMOTE/exp/$RUN" "$e" --exclude "check/**" --exclude "**/lat/**" --exclude "*scoring_r2*.tar" --transfers 8
  echo "[score] $(date +%T) $RUN: decode_r2.py --stage $ARGS"
  # shellcheck disable=SC2086
  if python3 scripts/round2/decode_r2.py --run-id "$RUN" --stage $ARGS; then res=OK; else res=FAILED; fi
  tag=$(grep -o -- '--tag [^ ]*' <<<"$ARGS" | cut -d' ' -f2)
  tarf=scoring_r2_${STAGE}${tag:+_$tag}.tar
  (cd "$e" && tar -cf "$tarf" --exclude='*/lat/*' --exclude='*/ark/*' --exclude='*.tar' --exclude='*/ark' \
     $(ls -d decode decode_* 2>/dev/null))
  rc_retry copy "$e" "$REMOTE/exp/$RUN" --include "/$tarf" --include "/decode/scores_r2.json" --include "/decode_*/per.json" || res="$res upload-failed"
  (cd "$e" && for f in "$tarf" decode/scores_r2.json decode_*/per.json; do
     [ -f "$f" ] && printf '%s/%s\t%s\n' "$RUN" "$f" "$(stat -c %s "$f")"; done) >> "/content/logs/$JOB.manifest.tmp"
  rc_retry copy results/round2/results_r2.csv "$REMOTE/results/round2/" || res="$res csv-upload-failed"
  cp results/round2/results_r2.csv /content/logs/results_r2.csv 2>/dev/null || true
  echo "$RUN $STAGE${tag:+ $tag} $res $(( $(date +%s) - t0 )) s" >> "$ST"
done
mv "/content/logs/$JOB.manifest.tmp" "/content/logs/$JOB.manifest"
echo "DONE $(date +%FT%T)" >> "$ST"
rc_retry copy /content/logs "$REMOTE/logs/colab" --include "$JOB*" || true
