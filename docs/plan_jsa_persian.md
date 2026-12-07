# Plan: JSA-SPG on Persian (preparation only; nothing here has been trained)

Status: **plan for Prof. Ou's approval.** No JSA run has been started. Every number below is either measured on this project's
data (with the script named) or read from the cited code/paper; anything else is labelled as unknown.

Source read: CAT `master` @ `bbbcc610e7810f3d4dd5db6ae5239f4cf6c54bb7` (`https://github.com/thu-spmi/CAT`), recipe `egs/JSA-SPG/`,
trainer `cat/ctc/train_jsa.py`, manager `cat/shared/manager_jsa.py`; paper arXiv 2507.06249. Our pinned CAT commit `2340970f04`
already contains the JSA code: `train_jsa.py` and `manager_jsa.py` are byte-identical in both (checked with `diff`), so no second checkout is needed.

## 1. What JSA-SPG does, and where it is in the code

Three CTC models share one latent phoneme sequence h for each (speech x, text y): S2P `p(h|x)`, P2G `p(y|h)` and G2P `q(h|y)`.
G2P is the **proposal** of a Metropolis independence sampler; S2P and P2G define the target.

| Step | Code (`cat/ctc/train_jsa.py`) |
|---|---|
| Propose: G2P (input = characters of the transcript) is run, `n_samples` paths are drawn from its per-position softmax, then CTC-collapsed | `:136-138`, `_sample` `:256-269` (`ctc_align.align_` at `:264`) |
| Importance weight `log w = loss_G2P - loss_S2P - loss_P2G` (all length-normalised CTC losses) | `:152`, `:155`, `:160`, `:164` |
| Accept/reject each new sample against the current one. The chain starts again in every forward pass from the first G2P sample (`z_old` is created empty at `:131-133`); the comments mention a cache across epochs, but this code has none. Proposals with a zeroed (infeasible) loss are rejected | `:166-189`, `accept_reject` `:271-282` |
| Update all three models on the kept sample `z_old` (P2G loss `:192-194`, G2P and S2P losses `:200-201`, summed `:209-211`) | `:191-217` |
| Semi-supervised: for utterances in `supervised_trans`, the gradient target for G2P and S2P is replaced by the gold phonemes | `replace_supervised` `:295-309`, used at `:196-197`; file read at `:107-113` |
| Zero-length samples are replaced by a single dummy phoneme | `validate_zlen_and_pad` `:311-323` |
| CTC loss is built with `zero_infinity=True` | `:103` |
| Models, init checkpoints and freezing flags | `build_model` `:478-625` (init `:590-623`, `strict=False`) |

Recipe layout (`egs/JSA-SPG/readme.md:55-64`, `jsa_exp/readme.md:9-31`): (1) fine-tune Whistle as S2P on the small gold set;
(2) decode the whole training set with it and use those phoneme strings to train P2G (`jsa_exp/readme.md:12`) and G2P
(`:13`; `g2p_exp/readme.md:11-12`, character tokenizer `:14-30`, packing `:36-41`, training `:43-48`); (3) pack with
`local/pkl_spg_data.py`; (4) mix gold and unlabeled sets with `tr_set_weight` (`jsa_exp/readme.md:25`, `manager_jsa.py:92-94`);
(5) train with `python utils/pipeline/asr.py <exp> --sta 3 --sto 3` (`jsa_exp/readme.md:30`).
Reference config (Polish): `n_samples` 10 and `supervised_trans` `config.json:28-31`; P2G/G2P are 8-layer, 512-dim,
4-head Transformers (`config.json:32-57`); Adam lr 3e-5, `min_step` 30000, `n_tol` 25 (`config.json:58-76`);
batch 360, `check_freq` 379 (`hyper-p.json:19-20`). The paper reports 100 gold utterances (about 10 minutes) and `m = 10` samples per item.

## 2. Mapping onto our Persian data

* **Gold bootstrap set.** The 100 utterances in `handcheck_100.csv` once hand-corrected (step D, not yet filled by the user). They play the role of the
  paper's 100 sentences: S2P is fine-tuned from Whistle on them, they fill `supervised_trans`, and they get a high `tr_set_weight`.
* **G2P proposals under comparison: L-G2P (23 phones, short vowels mostly missing) vs L-vow (29 phones).** Two ways to use a lexicon, to be decided (open question 2):
  (a) *weak-label initialisation*: concatenate the lexicon pronunciation of every word of every training transcript (plus a `|` word boundary as in the CSV) to get
  utterance-level weak phoneme strings, and use them to initialise G2P/P2G exactly where the recipe uses S2P-decoded strings; (b) as (a) but for S2P as well.
  The experimental question is then whether JSA, given the same 100 gold utterances, repairs L-G2P's missing short vowels and approaches or beats L-vow.
* **Data.** 78,005 training utterances (full, 77.7 h); all JSA runs use the same test set and WER scoring as round 2 so the numbers are comparable
  (P2G beam output vs our graph decoding is open question 4).

## 3. The CTC length constraint (this is the main technical risk)

The G2P model reads characters and writes phonemes through CTC, so it needs `#chars >= #phones + #adjacent-identical-phones`
(paper: "for a very small portion of utterances with lengths that do not meet the CTC restrictions, we discard them").
Persian writes few short vowels, so the phone sequence is often longer than the letter sequence. Measured on our data with
`scripts/round2/ctc_len_check.py` (input = letters + one symbol per word gap; first pronunciation of each word; utterances with a word missing from the lexicon excluded:
29 train, 14 test), result file `results/round2/ctc_len_check.json`:

| lexicon | train utts violating CTC | test utts violating | phones per input symbol, median / p99 / max (train) | violating if every input symbol is repeated 2x | 3x |
|---|---|---|---|---|---|
| L-G2P | 1,138 / 77,976 = **1.46%** | 127 / 10,741 = 1.18% | 0.833 / 1.10 / 1.75 | 0.00% | 0.00% |
| L-vow | 49,621 / 77,976 = **63.64%** | 6,738 / 10,741 = 62.73% | 1.04 / 1.50 / 2.00 | **0.17%** | 0.00% |

Consequences and what the code does about them:
1. With L-G2P the paper's recipe applies as is (discard the 1.5%).
2. With L-vow, plain character input is **unusable**: 64% of utterances are CTC-infeasible. It is worse than "discard", because the code does not drop them:
   `ctc_loss(..., zero_infinity=True)` (`train_jsa.py:103`) turns an infeasible loss into 0, and utterances whose losses are 0 are masked out
   (`inf_new` `:161`, `inf_old` `:203-207`, and `accept_reject` always rejects them `:279-280`). A gold or weak target that is too long would therefore be **silently ignored**.
   Any run on L-vow must log the fraction of masked utterances per step (the recipe does not log it, as far as I read).
3. Proposed fix, to be approved: repeat each input character k times before the G2P Transformer (k = 2 gives 0.17% violations for L-vow, k = 3 gives 0%). This only changes how the G2P input is
   built (`y_char`, packed by `local/pkl_p2g_data.py --g2p`, `:266`, `:334-343`) and the `ly_char` lengths passed at `train_jsa.py:136`; sampling then draws paths of length k*T (`_sample` `:256-269`). Using the same k for L-G2P keeps the two arms identical except for the lexicon.
   The G2P Transformer has 512 positions by default (`cat/shared/encoder.py:601` in master): the longest training transcript has 201 characters, so k = 2 always fits; with k = 3, 10 utterances would not.
   Alternative: word-level or grapheme-cluster input with learned multi-phone emission (more change; not proposed first).
4. The sampling itself cannot violate the rule (a path of length T collapses to at most T phones); only gold/weak targets can.

## 4. Compute estimate

Only measured anchors are used; the JSA step cost has **not** been measured and is not guessed here.
* GPU: Quadro RTX 6000, 24 GB. The lease ends 2026-12-10 00:46 UTC, so this plan can only run on this machine if approved very soon (and the round-2 seed queue is still using the GPU).
* Measured anchor: a plain S2P CTC step (Whistle-small, effective batch 128, fp16) took **1.0 s/step** on this GPU (PROGRESS.md, section C benchmark; coarse, about +-0.2 s) and 1.25 s on an L4.
  A JSA step contains one S2P forward/backward like that, plus per sample (10 of them) two CTC losses and one P2G Transformer forward, plus one more P2G forward/backward (`train_jsa.py:147-194`), in a Python loop over the 10 samples, so it cannot be cheaper than the anchor.
* Floor from the recipe's own schedule: `min_step` 30000 (`config.json:61`) at >= 1.0 s/step is **>= 8.3 GPU-hours per run**. This is a lower bound, not a prediction. It assumes our batch of 128, not the recipe's 360. For comparison, our seed-0 Whistle-initialised runs stopped at 4,503 to 8,058 updates at 10 h and at 28,060 to 37,820 on the full data, so `min_step` 30000 is in the range of our full-data runs and several times our 10 h runs.
* Not known without running: memory (the recipe's batch is 360; gradient accumulation is available, `grad_accum_fold`, `manager_jsa.py:464`), true seconds per step, and the pre-steps (S2P fine-tune on 100 utterances, S2P decoding of 78k utterances, P2G and G2P pre-training).
* Proposed measurement before committing: a 200-step JSA benchmark on a 10-hour subset (about 10 minutes of GPU), as done for the round-2 queue. This is training, so it needs approval.
* Runs implied by the comparison: 2 arms (L-G2P, L-vow) x at least 1 seed, plus controls ("S2P on the 100 gold utterances only" and "SPG initialised from the weak labels without JSA"). By the floor above, the 2 JSA runs alone are >= 17 GPU-h.

## 5. Open questions for Prof. Ou

1. **Gold set size/selection:** is 100 utterances right, and may it be chosen to cover short-vowel contexts (the recipe has `select_seq_via_phn_freq.py` in `egs/JSA-SPG/local/`), or must it be random as in the paper? Hand-correction effort is the real cost.
2. **How should a lexicon enter?** The paper's G2P/P2G are initialised from S2P-decoded strings (`jsa_exp/readme.md:12-13`), not from a dictionary. Is "weak labels from a lexicon" the intended comparison between L-G2P and L-vow?
3. **Input representation for the CTC G2P** (section 3): repeat k = 2, or another scheme? Persian also needs word-boundary and ZWNJ handling in the phone strings (`|` in the hand-check CSV), and P2G must emit ZWNJ-correct BPE (our `_id` tokenizer).
4. **Evaluation:** report P2G (beam/MLS) WER as in the paper, or also our WFST pipeline over S2P log-probs with the L-vow lexicon, so results line up with the round-2 tables? The second is like-for-like.
5. **Recipe details to confirm:** the Polish `config.json:28` names the block `"sampler"`, but `train_jsa.py:517` requires `"jsa"` (the Indonesian config uses `"jsa"`); we would follow the Indonesian one.
   Is the sample cache across epochs (`cache_enabled`, `train_jsa.py:90`, unused) deliberately left out? Our two local patches (CTC on CUDA in `cat/ctc/train.py`, sampler seed in `cat/shared/manager.py`) do not touch the JSA files:
   CTC precision under amp must be tested there, and `manager_jsa.py:96-103` also builds the sampler without a seed.
6. **Compute:** the lease ends 2026-12-10; is another machine available for >= 17 GPU-h, or should the plan be scaled down (10 h subset, smaller `min_step`)?
7. **Seeds:** one seed per arm first (as in the paper), or 3 as in round 2? The round-2 seed results (part C) will give the noise level to compare against.
