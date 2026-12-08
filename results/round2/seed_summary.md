# Seed variation (test LM WER, dev-tuned LM weight)

mean ± sample std (n-1) over seeds 0, 1, 2; seed 0 = round-2 run (Colab L4/A100; S2 full: RTX 6000), seeds 1-2 = RTX 6000, same config. full = 77.7 h, seeds 0 and 1 only (a std over 2 seeds is very rough).

| system | size | n seeds | test WER mean ± std | min–max | seed 0 / 1 / 2 | dev WER | seg-free CER | greedy PER | LM weights |
|---|---|---|---|---|---|---|---|---|---|
| S2 rerun (BPE500, Whistle init) | 10h | 3 | **39.36 ± 0.25** | 39.20–39.65 | 39.65 / 39.20 / 39.23 | 29.48 ± 0.44 | 16.33 ± 0.20 | – | 0.5 / 0.6 / 0.6 |
| P1 L-vow | 10h | 3 | **35.65 ± 0.16** | 35.47–35.76 | 35.71 / 35.76 / 35.47 | 26.52 ± 0.22 | 11.37 ± 0.15 | 12.73 ± 0.29 | 1.1 / 1 / 1.1 |
| P1 L-G2P | 10h | 3 | **38.83 ± 0.11** | 38.76–38.96 | 38.76 / 38.77 / 38.96 | 29.03 ± 0.03 | 11.22 ± 0.26 | 10.18 ± 0.05 | 1.1 / 1 / 1.1 |
| S2 rerun (BPE500, Whistle init) | 1h | 3 | **62.37 ± 1.37** | 61.04–63.77 | 62.30 / 63.77 / 61.04 | 54.33 ± 1.11 | 35.86 ± 1.47 | – | 0.5 / 0.6 / 0.6 |
| P1 L-vow | 1h | 3 | **41.80 ± 0.03** | 41.78–41.83 | 41.78 / 41.83 / 41.79 | 32.85 ± 0.12 | 14.93 ± 0.29 | 18.67 ± 0.02 | 1.1 / 1 / 1.1 |
| P1 L-G2P | 1h | 1 | **47.18** | 47.18–47.18 | 47.18 / – / – | 37.25 | 16.27 | 16.49 | 1 / – / – |
| S2 (BPE500, Whistle init) | full | 1 | **32.18** | 32.18–32.18 | 32.18 / – / – | 22.68 | 12.35 | – | 0.6 / – / – |
| P1 L-vow | full | 1 | **32.59** | 32.59–32.59 | 32.59 / – / – | 23.37 | 10.06 | 9.27 | 1.1 / – / – |

## Orderings per seed (test LM WER differences A − B)

| comparison | size | A − B for seed 0 / 1 / 2 | holds for every seed | seeds present |
|---|---|---|---|---|
| S2 worse than P1 L-vow (S2 - P1 L-vow > 0) | 10h | +3.94 / +3.44 / +3.76 | yes | 3 of 3 |
| S2 worse than P1 L-vow (S2 - P1 L-vow > 0) | 1h | +20.52 / +21.94 / +19.25 | yes | 3 of 3 |
| P1 L-G2P worse than P1 L-vow (L-G2P - L-vow > 0) | 10h | +3.05 / +3.01 / +3.49 | yes | 3 of 3 |
| P1 L-G2P worse than P1 L-vow (L-G2P - L-vow > 0) | 1h | +5.40 / – / – | yes so far | 1 of 3 |
| S2 better than P1 L-vow (S2 - P1 L-vow < 0) | full | -0.41 / – / – | yes so far | 1 of 2 |
