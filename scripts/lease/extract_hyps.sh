#!/bin/bash
# Unpack the hypotheses the bootstrap needs (test lm_r2_best.hyp, greedy_r2.hyp) from each run's scoring tars (score, then the
# newer lm stage over it). bootstrap_ci.py asserts every point estimate equals results_r2.csv, so a wrong tar order fails loudly.
cd "$HOME/persian_asr_data/exp" || exit 1
for r in fa_P*_s* fa_S2r_*_s* fa_S2_full*_s*; do
  [ -d "$r" ] || continue
  for t in scoring_r2_score.tar scoring_r2_score_local.tar scoring_r2_lm.tar; do
    [ -f "$r/$t" ] && tar -xf "$r/$t" -C "$r" --wildcards 'decode/test/lm_r2_best.hyp' 'decode/dev/lm_r2_best.hyp' 'decode/*/greedy_r2.hyp' 2>/dev/null
  done
done
ls fa_*/decode/test/lm_r2_best.hyp | wc -l
