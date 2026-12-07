#!/bin/bash
# Upload a scored run's outputs to Drive and verify them (size + MD5) against Drive.
#   scripts/lease/upload_scoring.sh RUN_ID RESULTS_CSV [SUFFIX]
# Uploads exp/RUN/scoring_r2_score<SUFFIX>.tar (hyps, fst logs; no lattices, no log-probs), decode/scores_r2<SUFFIX>.json,
# decode_*/per.json, and the results csv (results/round2/ on Drive). rclone copy only: nothing is deleted on Drive.
# SUFFIX (e.g. _local) keeps a locally produced result from overwriting a file another machine may still write.
RUN=$1; CSV=$2; SUF=${3:-}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
export DATA=$HOME/persian_asr_data
. "$REPO/scripts/colab/drive_io.sh"
e=$DATA/exp/$RUN; M=$HOME/joblogs/manifests; mkdir -p "$M"
tarf=scoring_r2_score${SUF}.tar
(cd "$e" && tar -cf "$tarf" --exclude='*/lat/*' --exclude='*/ark/*' --exclude='*.tar' --exclude='*/ark' $(ls -d decode decode_* 2>/dev/null)) || exit 1
[ -n "$SUF" ] && cp "$e/decode/scores_r2.json" "$e/decode/scores_r2${SUF}.json"
ok=0
rc_retry copy "$e" "$REMOTE/exp/$RUN" --include "/$tarf" --include "/decode/scores_r2${SUF}.json" --include "/decode_*/per.json" || ok=1
(cd "$e" && for f in "$tarf" decode/scores_r2${SUF}.json decode_*/per.json; do
   [ -f "$f" ] && printf '%s/%s\t%s\t%s\n' "$RUN" "$f" "$(stat -c %s "$f")" "$(md5sum < "$f" | cut -d' ' -f1)"; done) > "$M/score_$RUN$SUF.manifest"
python3 "$REPO/scripts/colab/verify_upload.py" "$M/score_$RUN$SUF.manifest" || ok=1
if [ -f "$REPO/$CSV" ]; then
  rc_retry copy "$REPO/$CSV" "$REMOTE/results/round2/" || ok=1
  rclone check "$REPO/results/round2" "$REMOTE/results/round2" --one-way --include "$(basename "$CSV")" -q 2>&1 | tail -2 || ok=1
fi
echo "[upload_scoring] $RUN$SUF ok=$((1-ok))"
exit $ok
