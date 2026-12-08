# Bootstrap 95% CIs (test)

utterances resampled with replacement (n = all 10,755 test utterances, `--reps` replicates, seed 20261207);
a replicate's WER = sum of word errors / sum of reference words over the drawn utterances (corpus-level, as the point
estimate); 95% CI = 2.5th and 97.5th percentiles. Per-utterance errors come from the same text preparation and jiwer
alignment as persian_asr.decoding.score, and the point estimate of every system is asserted equal to results_r2.csv.

| system | LM WER | 95% CI | greedy PER | 95% CI |
|---|---|---|---|---|
| fa_P0-lg2p_10h_s0 | 70.94 | 70.4–71.45 | 33.99 | 33.68–34.29 |
| fa_P0-lg2p_full_s0 | 48.93 | 48.31–49.53 | 17.45 | 17.16–17.72 |
| fa_P0-lvow_10h_s0 | 67.02 | 66.47–67.55 | 36.51 | 36.23–36.78 |
| fa_P1-lg2p_10h_s0 | 38.76 | 38.21–39.29 | 10.13 | 9.92–10.34 |
| fa_P1-lg2p_10h_s1 | 38.77 | 38.19–39.31 | 10.19 | 9.97–10.39 |
| fa_P1-lg2p_10h_s2 | 38.96 | 38.4–39.5 | 10.23 | 10.01–10.44 |
| fa_P1-lg2p_1h_s0 | 47.18 | 46.6–47.72 | 16.49 | 16.26–16.72 |
| fa_P1-lg2p_1h_s1 | 47.74 | 47.13–48.34 | 16.79 | 16.55–17.0 |
| fa_P1-lg2p_1h_s2 | 47.09 | 46.51–47.65 | 16.18 | 15.97–16.41 |
| fa_P1-lg2p_full_s0 | 35.04 | 34.48–35.56 | 6.85 | 6.64–7.05 |
| fa_P1-lvow_10h_s0 | 35.71 | 35.18–36.22 | 12.72 | 12.5–12.93 |
| fa_P1-lvow_10h_s1 | 35.76 | 35.21–36.27 | 13.03 | 12.81–13.24 |
| fa_P1-lvow_10h_s2 | 35.47 | 34.92–36.0 | 12.45 | 12.22–12.66 |
| fa_P1-lvow_1h_s0 | 41.78 | 41.23–42.32 | 18.65 | 18.42–18.85 |
| fa_P1-lvow_1h_s1 | 41.83 | 41.27–42.4 | 18.68 | 18.45–18.9 |
| fa_P1-lvow_1h_s2 | 41.79 | 41.26–42.33 | 18.68 | 18.45–18.89 |
| fa_P1-lvow_full_s0 | 32.59 | 32.06–33.11 | 9.27 | 9.06–9.5 |
| fa_P1-lvow_full_s1 | 32.57 | 32.06–33.1 | 9.36 | 9.15–9.57 |
| fa_S2_full_bpe500_s0 | 32.18 | 31.68–32.68 | – | – |
| fa_S2_full_bpe500_s1 | 32.33 | 31.82–32.83 | – | – |
| fa_S2r_10h_bpe500_id_s0 | 39.65 | 39.16–40.16 | – | – |
| fa_S2r_10h_bpe500_id_s1 | 39.2 | 38.7–39.74 | – | – |
| fa_S2r_10h_bpe500_id_s2 | 39.23 | 38.73–39.79 | – | – |
| fa_S2r_1h_bpe500_id_s0 | 62.3 | 61.81–62.76 | – | – |
| fa_S2r_1h_bpe500_id_s1 | 63.77 | 63.28–64.26 | – | – |
| fa_S2r_1h_bpe500_id_s2 | 61.04 | 60.56–61.53 | – | – |

| A | B | WER A − B | 95% CI | share of replicates with A ≤ B |
|---|---|---|---|---|
| fa_S2r_10h_bpe500_id_s0 | fa_P1-lvow_10h_s0 | 3.94 | 3.61 to 4.28 | 0.0 |
| fa_S2r_10h_bpe500_id_s0 | fa_P1-lg2p_10h_s0 | 0.89 | 0.51 to 1.27 | 0.0 |
| fa_P1-lg2p_10h_s0 | fa_P1-lvow_10h_s0 | 3.05 | 2.76 to 3.33 | 0.0 |
| fa_S2r_1h_bpe500_id_s0 | fa_P1-lvow_1h_s0 | 20.52 | 20.05 to 20.98 | 0.0 |
| fa_S2r_1h_bpe500_id_s0 | fa_P1-lg2p_1h_s0 | 15.12 | 14.6 to 15.58 | 0.0 |
| fa_P1-lg2p_1h_s0 | fa_P1-lvow_1h_s0 | 5.4 | 5.04 to 5.76 | 0.0 |
| fa_S2_full_bpe500_s0 | fa_P1-lvow_full_s0 | -0.41 | -0.71 to -0.09 | 0.994 |
| fa_S2_full_bpe500_s0 | fa_P1-lg2p_full_s0 | -2.86 | -3.18 to -2.54 | 1.0 |
| fa_P1-lg2p_full_s0 | fa_P1-lvow_full_s0 | 2.45 | 2.18 to 2.75 | 0.0 |
| fa_P0-lg2p_10h_s0 | fa_P0-lvow_10h_s0 | 3.92 | 3.52 to 4.29 | 0.0 |
| fa_P0-lvow_10h_s0 | fa_P1-lvow_10h_s0 | 31.31 | 30.82 to 31.77 | 0.0 |
| fa_P0-lg2p_10h_s0 | fa_P1-lg2p_10h_s0 | 32.18 | 31.63 to 32.67 | 0.0 |
| fa_P0-lg2p_full_s0 | fa_P1-lg2p_full_s0 | 13.89 | 13.52 to 14.29 | 0.0 |
