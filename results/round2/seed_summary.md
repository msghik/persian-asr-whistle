# Seed variation (test LM WER, dev-tuned LM weight)

mean ± sample std (n-1) over seeds 0, 1, 2; seed 0 = round-2 run (Colab L4/A100), seeds 1-2 = RTX 6000, same config.

| system | size | n seeds | test WER mean ± std | min–max | seed 0 / 1 / 2 | dev WER | seg-free CER | greedy PER | LM weights |
|---|---|---|---|---|---|---|---|---|---|
| S2 rerun (BPE500, Whistle init) | 10h | 2 | **39.42 ± 0.32** | 39.20–39.65 | 39.65 / 39.20 / – | 29.55 ± 0.59 | 16.32 ± 0.28 | – | 0.5 / 0.6 / – |
| P1 L-vow | 10h | 2 | **35.73 ± 0.04** | 35.71–35.76 | 35.71 / 35.76 / – | 26.62 ± 0.18 | 11.46 ± 0.04 | 12.88 ± 0.22 | 1.1 / 1 / – |
| P1 L-G2P | 10h | 2 | **38.77 ± 0.01** | 38.76–38.77 | 38.76 / 38.77 / – | 29.02 ± 0.01 | 11.13 ± 0.30 | 10.16 ± 0.04 | 1.1 / 1 / – |
| S2 rerun (BPE500, Whistle init) | 1h | 1 | **62.30** | 62.30–62.30 | 62.30 / – / – | 54.56 | 37.04 | – | 0.5 / – / – |
| P1 L-vow | 1h | 1 | **41.78** | 41.78–41.78 | 41.78 / – / – | 32.72 | 15.06 | 18.65 | 1.1 / – / – |

## Orderings per seed (test LM WER differences A − B)

| comparison | size | A − B for seed 0 / 1 / 2 | holds for every seed | seeds present |
|---|---|---|---|---|
| S2 worse than P1 L-vow (S2 - P1 L-vow > 0) | 10h | +3.94 / +3.44 / – | yes so far | 2 of 3 |
| S2 worse than P1 L-vow (S2 - P1 L-vow > 0) | 1h | +20.52 / – / – | yes so far | 1 of 3 |
| P1 L-G2P worse than P1 L-vow (L-G2P - L-vow > 0) | 10h | +3.05 / +3.01 / – | yes so far | 2 of 3 |
