#!/usr/bin/env bash
# Colab CPU (after score_job.sh setup on the same VM): bootstrap CIs on test (scripts/round2/bootstrap_ci.py).
#   bash scripts/colab/bootstrap_job.sh RUN_ID ...
# Restores each run's decode/test/{lm_r2_best,greedy_r2}.hyp from its scoring tars on Drive (the newest copy of each
# file wins: tar keeps the scoring VM's mtimes), runs the bootstrap, uploads results/round2/bootstrap_ci.{json,md}.
set -euo pipefail
REPO=/content/persian-asr-whistle
export DATA=${PERSIAN_ASR_DATA:-/root/persian_asr_data}
. "$REPO/scripts/colab/drive_io.sh"
for RUN in "$@"; do
  t=$DATA/scoring_tars/$RUN; e=$DATA/exp/$RUN; mkdir -p "$t" "$e"
  rc_retry copy "$REMOTE/exp/$RUN" "$t" --include "/scoring_r2_score.tar" --include "/scoring_r2_lm.tar"
  for f in scoring_r2_score.tar scoring_r2_lm.tar; do
    [ -f "$t/$f" ] && tar -xf "$t/$f" -C "$e" --keep-newer-files decode/test/lm_r2_best.hyp decode/test/greedy_r2.hyp 2>/dev/null || true
  done
  ls -l "$e/decode/test/lm_r2_best.hyp" "$e/decode/test/greedy_r2.hyp"
done
cd "$REPO"
python3 scripts/round2/bootstrap_ci.py
rc_retry copy results/round2 "$REMOTE/results/round2" --include "/bootstrap_ci.*"
echo BOOTSTRAP_DONE
