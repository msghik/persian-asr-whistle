# Seed variation (test LM WER, dev-tuned LM weight)

mean ± sample std (n-1) over seeds 0, 1, 2; seed 0 = round-2 run (Colab L4/A100), seeds 1-2 = RTX 6000, same config.

| system | size | n seeds | test WER mean ± std | min–max | seed 0 / 1 / 2 | dev WER | seg-free CER | greedy PER | LM weights |
|---|---|---|---|---|---|---|---|---|---|
| S2 rerun (BPE500, Whistle init) | 10h | 3 | **39.36 ± 0.25** | 39.20–39.65 | 39.65 / 39.20 / 39.23 | 29.48 ± 0.44 | 16.33 ± 0.20 | – | 0.5 / 0.6 / 0.6 |
| P1 L-vow | 10h | 3 | **35.65 ± 0.16** | 35.47–35.76 | 35.71 / 35.76 / 35.47 | 26.52 ± 0.22 | 11.37 ± 0.15 | 12.73 ± 0.29 | 1.1 / 1 / 1.1 |
| P1 L-G2P | 10h | 3 | **38.83 ± 0.11** | 38.76–38.96 | 38.76 / 38.77 / 38.96 | 29.03 ± 0.03 | 11.22 ± 0.26 | 10.18 ± 0.05 | 1.1 / 1 / 1.1 |
| S2 rerun (BPE500, Whistle init) | 1h | 1 | **62.30** | 62.30–62.30 | 62.30 / – / – | 54.56 | 37.04 | – | 0.5 / – / – |
| P1 L-vow | 1h | 1 | **41.78** | 41.78–41.78 | 41.78 / – / – | 32.72 | 15.06 | 18.65 | 1.1 / – / – |

## Orderings per seed (test LM WER differences A − B)

| comparison | size | A − B for seed 0 / 1 / 2 | holds for every seed | seeds present |
|---|---|---|---|---|
| S2 worse than P1 L-vow (S2 - P1 L-vow > 0) | 10h | +3.94 / +3.44 / +3.76 | yes | 3 of 3 |
| S2 worse than P1 L-vow (S2 - P1 L-vow > 0) | 1h | +20.52 / – / – | yes so far | 1 of 3 |
| P1 L-G2P worse than P1 L-vow (L-G2P - L-vow > 0) | 10h | +3.05 / +3.01 / +3.49 | yes | 3 of 3 |
