# Persian ASR on Common Voice 27.0: phoneme-based (P1) vs subword (S2) CTC baselines

Mohammad Sadegh Gholizadeh · 2026-12-08

**Summary.** With the vowelized lexicon L-vow, the phoneme model P1 (Whistle-small + phone CTC, WFST + word 4-gram) has lower test WER than the subword model S2 at 1 h (41.78 vs 62.30) and 10 h (35.71 vs 39.65); at 77.7 h S2 is slightly better, 2 seeds (mean 32.25 vs 32.58; seed 0: 32.18 vs 32.59, paired 95% CI -0.71 to -0.09). P1 with L-vow is better than with L-G2P at every size (+5.40 / +3.05 / +2.45 WER for L-G2P − L-vow at 1 h / 10 h / 77.7 h), so the short vowels that L-G2P omits matter. WER on the strict split is high in absolute terms (see below).

**Setup.** CV 27.0 fa, official dev/test; training pool without any dev/test sentence, text or speaker (1 h: 1,005 utts / 135 speakers; 10 h: 10,080 / 214; 77.7 h: 78,005 / 261; test 10,755 utts, 2,850 speakers). S2, P1: Whistle-small encoder, new output layer (P1: phone units; units missing from Whistle's inventory, added: pʰ); same schedule per size. Decoding: CAT WFST, word 4-gram on the training text, 21,000-word vocabulary for every system, LM weight tuned on dev (grid 0.1–1.5) and applied to test.

**Test WER %, LM-decoded (95% CI, utterance bootstrap) / segmentation-free CER %** (seed 0 of each system)

| system | 1 h | 10 h | 77.7 h |
|---|---|---|---|
| S2 (Whistle init, BPE-500) | **62.30** (61.81–62.76) / 37.04 | **39.65** (39.16–40.16) / 16.52 | **32.18** (31.68–32.68) / 12.35 |
| P1 L-G2P (phones) | **47.18** (46.60–47.72) / 16.27 | **38.76** (38.21–39.29) / 11.35 | **35.04** (34.48–35.56) / 9.42 |
| P1 L-vow (phones) | **41.78** (41.23–42.32) / 15.06 | **35.71** (35.18–36.22) / 11.48 | **32.59** (32.06–33.11) / 10.06 |

From scratch (P0, no Whistle) at 10 h: L-G2P 70.94, L-vow 67.02; L-G2P at 77.7 h: 48.93.

**Paired differences, test WER (95% CI):**

| A − B | 1 h | 10 h | 77.7 h |
|---|---|---|---|
| S2 − P1 L-vow | +20.52 (+20.05 to +20.98) | +3.94 (+3.61 to +4.28) | -0.41 (-0.71 to -0.09) |
| P1 L-G2P − P1 L-vow | +5.40 (+5.04 to +5.76) | +3.05 (+2.76 to +3.33) | +2.45 (+2.18 to +2.75) |

**Seed variation** (test LM WER, mean ± sample std over seeds; seed 0 trained on Colab (S2 at 77.7 h: RTX 6000), seeds 1–2 on an RTX 6000, same configs):

| system | size | seeds | mean ± std | seed 0 / 1 / 2 |
|---|---|---|---|---|
| S2 rerun (BPE500, Whistle init) | 10h | 3 | 39.36 ± 0.25 | 39.65 / 39.20 / 39.23 |
| P1 L-vow | 10h | 3 | 35.65 ± 0.16 | 35.71 / 35.76 / 35.47 |
| P1 L-G2P | 10h | 3 | 38.83 ± 0.11 | 38.76 / 38.77 / 38.96 |
| S2 rerun (BPE500, Whistle init) | 1h | 3 | 62.37 ± 1.37 | 62.30 / 63.77 / 61.04 |
| P1 L-vow | 1h | 3 | 41.80 ± 0.03 | 41.78 / 41.83 / 41.79 |
| P1 L-G2P | 1h | 3 | 47.34 ± 0.35 | 47.18 / 47.74 / 47.09 |
| S2 (BPE500, Whistle init) | 77.7h | 2 | 32.25 ± 0.11 | 32.18 / 32.33 / – |
| P1 L-vow | 77.7h | 2 | 32.58 ± 0.01 | 32.59 / 32.57 / – |

WER difference per seed: S2 worse than P1 L-vow at 10h: +3.94 / +3.44 / +3.76 (holds for every one of the 3 seeds); S2 worse than P1 L-vow at 1h: +20.52 / +21.94 / +19.25 (holds for every one of the 3 seeds); P1 L-G2P worse than P1 L-vow at 10h: +3.05 / +3.01 / +3.49 (holds for every one of the 3 seeds); P1 L-G2P worse than P1 L-vow at 1h: +5.40 / +5.91 / +5.30 (holds for every one of the 3 seeds); S2 better than P1 L-vow at 77.7h: -0.41 / -0.24 (holds for every one of the 2 seeds). Cells not in this table are one run (seed 0); the CIs cover test-set sampling only, not training variance.

**L-vow** (vowelized lexicon, 29 phones; L-G2P has 23):

- *Source, licence:* KaamelDict (Hugging Face MahtaFetrat/KaamelDict, 116,609 headwords) for words it contains, persian-byt5-g2p (trained on KaamelDict) for the rest; both GPL, so the lexicon is kept out of git. No permissive source covered enough words (WikiPron, CC BY-SA: 28% of vocabulary types).
- *Coverage:* KaamelDict covers 64.3% of the LM word types and 91.5% of LM tokens. Of the 21,000 decoding words, 13,542 (64.5%) come from the dictionary and 7,458 (35.5%) from the G2P model; ties between pronunciations: most probable, else first listed (212 ties, 907 unweighted multi-pronunciation words).
- *Symbol mapping:* one fixed table into the phone spelling of the lexicons: A→ɒ, a→æ, y→j, j→d͡ʒ, C→t͡ʃ, S→ʃ, Z→ʒ, q→ɣ, ?→ʔ, g→ɡ, p→pʰ, the rest unchanged.

**Segmentation errors (test, 10 h, error regions / word errors):** S2 1,187 / 2,272, P1 L-vow 1,675 / 3,218 (same letters as the reference but different spacing or ZWNJ, e.g. می کند vs می‌کند; P1 is worse here). Out-of-vocabulary regions: S2 6,044 / 13,975, P1 5,785 / 13,392; all other categories: S2 12,936, P1 9,675; total word errors S2 29,183, P1 26,285.

**Why absolute WER is high:** the split is strict (no test speaker, sentence or normalized text in training), and 10.38% of test word tokens are outside the word LM's vocabulary, so a word-level decoder cannot output them.
