#!/bin/bash
# Seed-variation queue (C). Resumable: re-running skips verified runs and CAT resumes a stopped one. Seeds are interleaved
# (s1 of the three 10h systems, then s2, then the 1h runs) so that, if time runs out, every system has the same number of seeds.
# A failed run is logged and the queue moves on.
# Per run: train.py -> best-3.pt -> decode_r2 --stage logprobs (dev, test) -> pack ark.tar -> touch TRAINED.
# Uploads are upload_queue.sh and scoring is score_queue.sh, so a slow Drive never holds the GPU (it did on 2026-12-07, 11:47-12:5x).
#   tmux new -d -s seedq 'bash scripts/lease/seed_queue.sh > ~/joblogs/seed_queue.out 2>&1'
REPO=$(cd "$(dirname "$0")/../.." && pwd)
export DATA=$HOME/persian_asr_data PERSIAN_ASR_DATA=$HOME/persian_asr_data
. "$REPO/scripts/colab/drive_io.sh"          # rc_retry, pack_arks, EXP_EXCLUDES, manifest_run (REMOTE=gdrive:persian_asr)
PY="bash $REPO/scripts/lease/py.sh"
LOG=$HOME/joblogs/seed_queue.log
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
 # second batch (user, 2026-12-08)
 "fa_P1-lg2p_1h_s1|--system P1 --lang fa --size 1h --lexicon lg2p --seed 1"
 "fa_P1-lg2p_1h_s2|--system P1 --lang fa --size 1h --lexicon lg2p --seed 2"
 "fa_S2_full_bpe500_s1|--system S2 --lang fa --size full --seed 1"
 "fa_P1-lvow_full_s1|--system P1 --lang fa --size full --lexicon lvow --seed 1"
)

for spec in "${RUNS[@]}"; do
  r=${spec%%|*}; args=${spec#*|}; e=$DATA/exp/$r
  { [ -f "$e/TRAINED" ] || [ -f "$e/UPLOAD_VERIFIED" ]; } && { say "$r: already trained"; continue; }
  while [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -lt 20 ]; do say "$r: WAITING, less than 20 GB free"; sleep 600; done
  say "$r: start ($args)"
  mkdir -p "$e"
  $PY scripts/train.py $args >> "$HOME/joblogs/train_$r.log" 2>&1; rc=$?
  [ $rc -eq 0 ] && { $PY scripts/round2/decode_r2.py --run-id "$r" --stage logprobs >> "$HOME/joblogs/train_$r.log" 2>&1; rc=$?; }
  if [ $rc -ne 0 ]; then say "$r: FAILED rc=$rc (see ~/joblogs/train_$r.log); next run"; continue; fi
  for s in dev test; do { tar -cf "$e/decode/$s/ark.tar.tmp" -C "$e/decode/$s" ark && mv "$e/decode/$s/ark.tar.tmp" "$e/decode/$s/ark.tar"; } || rc=1; done
  if [ $rc -ne 0 ]; then say "$r: FAILED packing the log-probs; next run"; continue; fi
  touch "$e/TRAINED"; say "$r: trained + log-probs ok (upload_queue.sh uploads it)"
done
say "QUEUE PASS DONE"
