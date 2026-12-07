# Round 2 headline results

LM decode: 21,000-word graphs, LM weight tuned on dev over 0.1-1.5 (step 0.1, early stop after 3 rises),
applied to test. 95% CI: utterance bootstrap on test (results/round2/bootstrap_ci.md). PER: greedy phone
output vs the run's own lexicon labels. No-LM: every word cost 0 (WER > 100% = word splitting, see REPORT).

## 10 h (headline: same data, same graphs)

| system | LM wt | dev WER | test WER | 95% CI | test WER (ZWNJ=space) | test CER | test CER seg-free | test S / D / I | greedy test PER | no-LM test WER |
|---|---|---|---|---|---|---|---|---|---|---|
| S2 rerun (BPE500, Whistle init) | 0.5 | 29.97 | **39.65** | 39.16–40.16 | 36.61 | 17.31 | 16.52 | 20743 / 5719 / 2721 | – | 45.09 |
| P1 L-G2P | 1.1 | 29.01 | **38.76** | 38.21–39.29 | 35.22 | 12.36 | 11.35 | 20285 / 5343 / 2901 | 10.13 | 178.14 |
| P1 L-vow | 1.1 | 26.5 | **35.71** | 35.18–36.22 | 32.44 | 12.45 | 11.48 | 18763 / 4503 / 3019 | 12.72 | 62.98 |

## 1 h

| system | LM wt | dev WER | test WER | 95% CI | test WER (ZWNJ=space) | test CER | test CER seg-free | test S / D / I | greedy test PER | no-LM test WER |
|---|---|---|---|---|---|---|---|---|---|---|
| S2 rerun (BPE500, Whistle init) | 0.5 | 54.56 | **62.3** | 61.81–62.76 | 60.34 | 37.62 | 37.04 | 30214 / 13867 / 1774 | – | 70.45 |
| P1 L-G2P | 1.0 | 37.25 | **47.18** | 46.6–47.72 | 43.83 | 17.23 | 16.27 | 24650 / 7561 / 2517 | 16.49 | 181.56 |
| P1 L-vow | 1.1 | 32.72 | **41.78** | 41.23–42.32 | 38.57 | 16.01 | 15.06 | 21819 / 6320 / 2615 | 18.65 | 78.22 |

## full (77.7 h; S2 full = the round-1 model re-decoded with the round-2 graphs)

| system | LM wt | dev WER | test WER | 95% CI | test WER (ZWNJ=space) | test CER | test CER seg-free | test S / D / I | greedy test PER | no-LM test WER |
|---|---|---|---|---|---|---|---|---|---|---|
| S2 (round-1 model) | 0.6 | 22.68 | **32.18** | 31.68–32.68 | 29.32 | 13.09 | 12.35 | 16278 / 4862 / 2544 | – | 34.98 |
| P1 L-G2P | 1.1 | 25.78 | **35.04** | 34.48–35.56 | 31.37 | 10.43 | 9.42 | 18130 / 4635 / 3029 | 6.85 | 172.89 |
| P1 L-vow | 1.1 | 23.37 | **32.59** | 32.06–33.11 | 29.26 | 11.01 | 10.06 | 16895 / 4151 / 2942 | 9.27 | 54.2 |
| P0 L-G2P | 0.9 | 37.3 | **48.93** | 48.31–49.53 | 45.6 | 19.78 | 18.85 | 25485 / 8154 / 2380 | 17.45 | 171.96 |

## P0: phone CTC from scratch (no Whistle), 10 h

| system | LM wt | dev WER | test WER | 95% CI | test WER (ZWNJ=space) | test CER | test CER seg-free | test S / D / I | greedy test PER | no-LM test WER |
|---|---|---|---|---|---|---|---|---|---|---|
| P0 L-G2P | 0.7 | 60.74 | **70.94** | 70.4–71.45 | 68.39 | 37.79 | 37.02 | 34074 / 16831 / 1314 | 33.99 | 178.23 |
| P0 L-vow | 0.8 | 57.2 | **67.02** | 66.47–67.55 | 64.61 | 36.99 | 36.2 | 33639 / 14122 / 1573 | 36.51 | 108.84 |

## Paired differences (test LM WER, bootstrap)

| A | B | A − B | 95% CI |
|---|---|---|---|
| S2 rerun (BPE500, Whistle init) 10h | P1 L-vow 10h | +3.94 | +3.61 to +4.28 |
| S2 rerun (BPE500, Whistle init) 10h | P1 L-G2P 10h | +0.89 | +0.51 to +1.27 |
| P1 L-G2P 10h | P1 L-vow 10h | +3.05 | +2.76 to +3.33 |
| S2 rerun (BPE500, Whistle init) 1h | P1 L-vow 1h | +20.52 | +20.05 to +20.98 |
| S2 rerun (BPE500, Whistle init) 1h | P1 L-G2P 1h | +15.12 | +14.60 to +15.58 |
| P1 L-G2P 1h | P1 L-vow 1h | +5.40 | +5.04 to +5.76 |
| S2 (round-1 model) full | P1 L-vow full | -0.41 | -0.71 to -0.09 |
| S2 (round-1 model) full | P1 L-G2P full | -2.86 | -3.18 to -2.54 |
| P1 L-G2P full | P1 L-vow full | +2.45 | +2.18 to +2.75 |
| P0 L-G2P 10h | P0 L-vow 10h | +3.92 | +3.52 to +4.29 |
| P0 L-vow 10h | P1 L-vow 10h | +31.31 | +30.82 to +31.77 |
| P0 L-G2P 10h | P1 L-G2P 10h | +32.18 | +31.63 to +32.67 |
| P0 L-G2P full | P1 L-G2P full | +13.89 | +13.52 to +14.29 |
