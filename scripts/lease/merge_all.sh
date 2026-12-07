#!/bin/bash
# Merge results_r2.csv + this lease's scoring CSVs into results_r2.csv (merge_results.py checks every LM row against the run's
# scores_r2.json: final grid, weight, WER, best not at an edge), then rebuild bootstrap CIs, headline tables, seed summary.
REPO=$(cd "$(dirname "$0")/../.." && pwd)
D=$HOME/persian_asr_data
rm -rf "$D/scores_flat"; mkdir -p "$D/scores_flat"
for e in "$D"/exp/fa_*; do
  r=$(basename "$e"); [ -f "$e/decode/scores_r2.json" ] && { mkdir -p "$D/scores_flat/$r"; ln -s "$e/decode/scores_r2.json" "$D/scores_flat/$r/scores_r2.json"; }
done
cd "$REPO" || exit 1
CSVS=$(ls results/round2/results_r2_local_*.csv results/round2/results_r2_seed_*.csv 2>/dev/null | sort)
cp results/round2/results_r2.csv "$HOME/joblogs/results_r2.before_merge.csv"
bash scripts/lease/py.sh scripts/round2/merge_results.py --scores "$D/scores_flat" results/round2/results_r2.csv $CSVS || exit 1
