#!/bin/bash
# Seed-variation queue (C). Resumable: re-running skips verified runs and CAT resumes a stopped one. Seeds are interleaved
# (s1 of the three 10h systems, then s2, then the 1h runs) so that, if time runs out, every system has the same number of seeds.
# A failed run is logged and the queue moves on.
# Per run: train.py -> best-3.pt -> decode_r2 --stage logprobs (dev, test) -> pack ark.tar -> Drive (rclone COPY only, nothing is
# deleted on Drive) -> size+MD5 check against Drive (verify_upload.py). Scoring is score_queue.sh (CPU, runs next to this).
#   tmux new -d -s seedq 'bash scripts/lease/seed_queue.sh > ~/joblogs/seed_queue.out 2>&1'
REPO=$(cd "$(dirname "$0")/../.." && pwd)
export DATA=$HOME/persian_asr_data PERSIAN_ASR_DATA=$HOME/persian_asr_data
. "$REPO/scripts/colab/drive_io.sh"          # rc_retry, pack_arks, EXP_EXCLUDES, manifest_run (REMOTE=gdrive:persian_asr)
PY="bash $REPO/scripts/lease/py.sh"
LOG=$HOME/joblogs/seed_queue.log; M=$HOME/joblogs/manifests; mkdir -p "$M"
say() { echo "[queue $(date '+%F %T')] $*" | tee -a "$LOG"; }

RUNS=(
 "fa_S2r_10h_bpe500_id_s1|--system S2r --lang fa --size 10h --seed 1"
 "fa_P1-lvow_10h_s1|--system P1 --lang fa --size 10h --lexicon lvow --seed 1"
 "fa_P1-lg2p_10h_s1|--system P1 --lang fa --size 10h --lexicon lg2p --seed 1"
 "fa_S2r_10h_bpe500_id_s2|--system S2r --lang fa --size 10h --seed 2"
 "fa_P1-lvow_10h_s2|--system P1 --lang fa --size 10h --lexicon lvow --seed 2"
 "fa_P1-lg2p_10h_s2|--system P1 --lang fa --size 10h --lexicon lg2p --seed 2"
 "fa_S2r_1h_bpe500_id_s1|--system S2r --lang fa --size 1h --seed 1"
 "fa_P1-lvow_1h_s1|--system P1 --lang fa --size 1h --lexicon lvow --seed 1"
 "fa_S2r_1h_bpe500_id_s2|--system S2r --lang fa --size 1h --seed 2"
 "fa_P1-lvow_1h_s2|--system P1 --lang fa --size 1h --lexicon lvow --seed 2"
)

upload() {  # $1 run
  local r=$1 e=$DATA/exp/$1 ok=0
  pack_arks "$e"
  rc_retry copy "$e" "$REMOTE/exp/$r" "${EXP_EXCLUDES[@]}" --transfers 4 || ok=1
  [ -d "$e/check" ] && { rc_retry copy "$e/check" "$REMOTE/exp/$r/check" --transfers 4 || ok=1; }
  manifest_run "$r" > "$M/$r.manifest"             # outside exp/<run>: the manifest must not list itself
  python3 "$REPO/scripts/colab/verify_upload.py" "$M/$r.manifest" >> "$LOG" 2>&1 || ok=1
  return $ok
}

for spec in "${RUNS[@]}"; do
  r=${spec%%|*}; args=${spec#*|}; e=$DATA/exp/$r
  [ -f "$e/UPLOAD_VERIFIED" ] && { say "$r: done (upload verified)"; continue; }
  say "$r: start ($args)"
  mkdir -p "$e"
  # checkpoint copy every 15 min while training (the local watcher keeps best-3 + latest; Drive keeps what was copied)
  ( while sleep 900; do rc_retry copy "$e/check" "$REMOTE/exp/$r/check" --min-age 60s --transfers 4 || true; done ) &
  SP=$!
  $PY scripts/train.py $args >> "$HOME/joblogs/train_$r.log" 2>&1; rc=$?
  [ $rc -eq 0 ] && { $PY scripts/round2/decode_r2.py --run-id "$r" --stage logprobs >> "$HOME/joblogs/train_$r.log" 2>&1; rc=$?; }
  kill $SP 2>/dev/null; wait $SP 2>/dev/null
  if [ $rc -ne 0 ]; then say "$r: FAILED rc=$rc (see ~/joblogs/train_$r.log); next run"; continue; fi
  say "$r: trained + log-probs ok; uploading"
  if upload "$r"; then touch "$e/UPLOAD_VERIFIED"; say "$r: upload verified"; else say "$r: UPLOAD NOT VERIFIED (re-run the queue to retry)"; fi
done
say "QUEUE PASS DONE"
