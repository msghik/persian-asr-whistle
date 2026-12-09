# PROGRESS

## Round 2 (from 2026-12-04): phoneme baseline P1 (+ S2 rerun, P0) on Google Colab via the Colab CLI

Brief: the user's round-2 instructions (2026-12-04) and Prof. Ou's doc `docs/lang_process_eng.md` (+ `docs/波斯语字母表.jpg`,
received by email). Code branch `round2` (from `worktree-server-pipeline` @f254e12; `main` does not contain round 1).
Rule unchanged: no number is reported unless a run produced it.

### Where things run
- VPS (CPU-only): code, git, driving Colab. All real work on Colab runtimes (CPU high-mem for data/LM/graphs/scoring,
  GPU only for training and log-prob computation). Persistent storage: `gdrive:persian_asr` (rclone).
- Colab CLI 0.8.0 (`uv tool install google-colab-cli --with keyrings.alt`; the token is kept by keyrings.alt's
  plaintext file backend, since the VPS has no OS keyring).
- **`colab ssh` returns HTTP 403** on this account (runtime proxy refuses SSH), so jobs are driven with
  `colab exec` through `scripts/colab/cx.sh` (run / detached bg job with log + pid / tail / push / secrets / wipe).
- **`colab upload` returns HTTP 500 if the target directory does not exist**: cx.sh uploads into /content and moves.
- Colab CPU high-mem runtime (measured 2026-12-04): 8 vCPU, 50 GB RAM, 226 GB disk, Ubuntu 24.04, Python 3.13,
  torch 2.14.1 preinstalled (same torch as round 1; system Python used, no venv). Cost 0.26 units/h.
- KenLM's Python module does not build on Python 3.13 from master.zip (pre-generated Cython source uses the removed
  `_PyGen_SetStopIterationValue`); `vm_setup.sh` regenerates `kenlm.cpp` with a current Cython first.
- Compute units at start: **738.96** (2026-12-04).

### LanguageNet Persian G2P: two artifacts
- `Iranian_Persian/Iranian_Persian_orthography_fst.txt` (the folder Prof. Ou linked) is a hand-written 1-state map
  with unweighted alternatives (و -> v/uː/o/oː, ی -> j/i/ɒː/eː). Most of its letter arcs use Arabic *presentation
  forms* (e.g. ﺝ U+FE9D, not ج U+062C) and ر has no arc, so it cannot transcribe normal text.
- `models/persian_2_2_2.fst.gz` is the trained Phonetisaurus model. Step 0 tests which one reproduces the student's
  labels in section 2 of Prof. Ou's doc.

### Step 0 — restore and measure (Colab CPU `cpu0`, 2026-12-04): DONE
- **Restore:** `vm_setup.sh` restored prep, lm, tok, exp, pretrained, smoke, cat_ws, repo_results, init (~3.4 GB, 604 s).
  `scripts/round2/verify_restore.py`: **50/50 checks OK** (`results/round2/step0_verify_restore.log`). Set sizes =
  data card (train_10m 169, 1h 1,005, 10h 10,080, full 78,005, dev 10,755, test 10,755). LM text 78,005 lines.
  Word list 21,052 = LM-text vocabulary. All 8 fa runs have best-3.pt. WER/CER recomputed from every restored
  greedy and LM hypothesis (dev+test) = results.csv.
  - `lm_train.text` lines are `lm0000000<TAB>text` (the first version of my check counted the ids as words).
  - Round-1 `wav.scp` paths start with `/home/cc/persian_asr_data/` (the lease); step 2 symlinks that to `$DATA`.
- **pytest (CPU): 51 passed, 1 skipped** = the 46 round-1 tests + 6 new. The skip is `tests/test_cat_ctc_patch.py`
  (needs CUDA); it must pass on the first GPU runtime.
- **ZWNJ in training text** (train_full, `results/round2/step0_text_stats.{md,json}`):
  - 27,802 of 446,896 tokens (6.22%) and 4,448 of 21,052 types (21.13%) contain ZWNJ; 28.49% of utterances.
- **Spelling variants** (anchored on ZWNJ words; a group = ZWNJ form / joined form / space form split at the ZWNJ):
  - 800 groups occur in >= 2 spellings, 103 in all 3.
  - They cover 40,561 tokens (9.08%); 4,814 occurrences are not in their group's majority spelling.
  - Top groups: آن‌ها (48 zwnj / 1,518 joined / 2 space), می‌کند (1,072 / 27 / 318),
    می‌خواهم (53 / 2 / 629), می‌توانم (77 / 0 / 515).
  - Caveat: some groups are two words that are sometimes joined with ZWNJ (به‌من 821x as "به من", که‌به, است‌که),
    so 9.08% is an upper bound on "one word, several spellings".
- **D6 light canonicalizer (measurement only, not used for training):**

  | text | LM vocab | dev OOV % | test OOV % |
  |---|---|---|---|
  | round-1 text | 21,052 | 7.82 | 10.38 |
  | canonicalized (می/نمی + ها/های → ZWNJ form) | 20,964 | 7.99 | 10.56 |

  - It changes 7,920 LM lines and 1,385 dev lines; the vocabulary shrinks by 88, but OOV goes UP (+0.17 / +0.18).
  - Why: joining "می X" into one token creates unseen combinations, where both parts were in vocabulary before.
- **G2P:**
  - **Build:** Phonetisaurus @f08d3df + OpenFst 1.7.2, both from source (`scripts/colab/build_g2p.sh`, cached on Drive).
    - Every earlier build returned an EMPTY pronunciation for every word, including the g2ps README example.
    - Cause: `-ffast-math` in Phonetisaurus' Makefile.am. OpenFst's `fstshortestpath` on the same saved lattice gives
      the right answer. Fixed with `CXXFLAGS=-fno-fast-math`.
    - Other build fixes: OpenFst shared (static clashes on `FLAGS_help`), and an rpath to the OpenFst libraries.
    - Acceptance: akan "ahyiakwa" -> `a ç i a ɥ a˥` (README phones; score 21.702 vs README 21.7336).
  - **The model Prof. Ou's pipeline used is `models/persian_2_2_2.fst`:** it reproduces **28/28** raw labels in
    section 2 of his doc exactly (`results/round2/step0_g2p_check.json`).
  - **Its input symbol table contains U+200C.** But only 1 of the top-50 words has ZWNJ (می‌کند), and joined vs
    split-at-ZWNJ input give the identical `m j k n d`, so joined input is not worse. **D4 decision: joined input**
    (the default).
  - Its output symbol table also has Cyrillic letters, Persian digits and `∅` (the model was trained on mixed
    sources); these are handled in step 3.
  - **50 most frequent words through L-G2P** (`results/round2/step0_top50_marked.tsv`, 33.64% of training tokens):
    - Reference pronunciations: `results/round2/step0_top50_reference.tsv`, written by Claude, **UNVERIFIED** —
      for the user to check.
    - **28/50 words miss at least one short vowel** (51.84% of these words' tokens): 36 short vowels missing
      (æ 21, e 7, o 8).
    - Also 7 j-for-i (می, کنید, نیست, ...) and 4 o-for-u/v (بود, دوست, روی, او).
    - The model behaves almost like a consonant-skeleton transliteration: ی -> j, final silent ه -> h (که -> k h),
      و -> o, ج -> `d z`, چ -> `t ʃ`.

### Step 2 — audio and features (Colab CPU `cpu0`): DONE
- CV 27.0 fa from MDC (dataset `cmu5xazgy00finq074vaqo1b3`, key from `~/.mdc.env`, never printed): 11,236,660,956 B
  in 132 s, sha256 `f71fd362846433376b529d3f2ce4258a4075d9da8fe2b0f4b12465c12672a65d`; 12 GB extracted.
  `/home/cc/persian_asr_data` -> `/root/persian_asr_data` symlink so round-1 `wav.scp` paths resolve unchanged:
  train_full 78,005 / dev 10,755 / test 10,755 entries, 0 missing files (`scripts/colab/step2_download.sh`).
- fbank80 extraction (`scripts/extract_feats.py --nj 8`): DONE, see Step 3 below.

### D2 check (`scripts/round2/check_d2.py` -> `results/round2/check_d2.json`): PASSED (2026-12-04, before features)
- train_1h 1,005 / train_10h 10,080 / train_full 78,005 / dev 10,755 / test 10,755 IDs = data card; unique;
  1h in 10h in full; train/dev/test pairwise disjoint; LM text = train_full text (D1/D3); all 32 round-1 dev/test
  hypothesis files cover exactly the dev/test IDs. Re-run with `--strict-feats` after Step 2 (feats.scp, labels).

### Decisions taken by the user on 2026-12-04 (after the brief)
- **Decoding vocabulary is 21,000 words in round 2, not round 1's 21,052** (D4: the 52 LM words without any
  pronunciation, all Latin script, are dropped from lexicon and LM; `DATA/lm/fa_clean/word_list_r2`). All round-2
  graphs (S2 rerun BPE, P1, P0; LM and flat0) use it. **Headline subword-vs-phoneme comparison = S2 rerun vs P1/P0**
  (same graphs); round-1 S1/S2 numbers and their Step-1 re-scoring (21,052 words) are secondary. Noted in REPORT.md.
- **P1 init:** the new `pʰ` row is a copy of Whistle-small's `p` row (not random); `t͡ʃ`/`d͡ʒ` load Whistle's own rows;
  recorded in the init JSON (`copied_units`) (`whistle.P1_ROW_COPIES`).
- **GPU budget rule:** after the 200-step A100 benchmark, if the measured cost fits in the 738-unit balance with a
  20% reserve, run the full priority list, then P0 L-G2P full and P1 L-vow full. Every GPU runtime is released when its
  job ends; units spent per run go into results.csv.
- **No-LM column (D9) for phoneme systems:** greedy -> PER only; plus a "nolm" WFST decode = LM weight 0, also for
  the S2 rerun. CAT's `cat/ctc/fst_decode.sh` passes `--acoustic-scale=acwt/lmwt`, so lmwt 0 divides by zero; the
  exact equivalent used is a G with cost 0 for every word (`DATA/lm/fa_flat0/flat0.arpa`, same 21,000 words + `<unk>`,
  log10 p = 0), decoded at lmwt 1 (`scripts/round2/step3_graphs.py`, `decode_r2.py`).
- **Checkpoint sync:** `rclone sync` limited to `gdrive:persian_asr/exp/<new round-2 run>/check/` (mirrors pruning:
  best-3 + latest), every 15 min, files younger than 60 s skipped; everything else `rclone copy` (`scripts/colab/gpu_job.sh`).
- MDC key supplied (stored in `~/.mdc.env`, 600).

### Step 3 — lexicons, phone set, graphs, labels (Colab CPU `cpu0`, 2026-12-04): DONE
- **Lexicons** (`scripts/round2/build_lexicons.py` -> `results/round2/lexicons_report.json`; files on Drive only):
  29,762 words (21,052 LM vocabulary + dev/test types). 75 words have no pronunciation (Latin script; no digit tokens
  occur), 52 of them in the LM vocabulary -> dropped from both lexicons and the LM (D4): **decoding vocabulary 21,000**.
  - L-G2P: 23 phones. Prof. Ou's word fix applied: بغلیمون (+ آووکادو, dev/test only).
  - L-vow: 29 phones. LM words from KaamelDict 12,608 (+934 via the ZWNJ-free form), from persian-byt5-g2p 7,458;
    212 KaamelDict prob ties and 907 multi-pronunciation words without probs -> first listed; 20 KaamelDict rows
    without pronunciation skipped; 4 pronunciations contained a space (dropped).
  - KAAMEL_MAP (KaamelDict/ByT5 symbol -> ours): A ɒ, a æ, e e, o o, i i, u u, y j, j d͡ʒ, C t͡ʃ, S ʃ, Z ʒ, q ɣ, ? ʔ,
    x x, g ɡ, p pʰ, r r, b d f h k l m n s t v z unchanged. Affricates use Whistle's tie-bar spelling.
- **Phones vs Whistle-small** (`results/round2/phones_vs_whistle.md`, units dumped to `results/round2/whistle_small_units.txt`
  from `tokenizer_mul10.tknz`): the only missing phone is **pʰ** (absent from whistle_small_units.txt:1-75; Prof. Ou's
  rule `docs/lang_process_eng.md:129`). `t͡ʃ` = whistle_small_units.txt:40, `d͡ʒ` = :50 (L-vow).
  P1 init: pʰ row copied from Whistle's `p` row (user, 2026-12-04).
- **Prof. Ou's 27-phone set (section 4) vs our lexicons** (`results/round2/phone_inventory_r2.md`):
  - absent from L-G2P (23): **a i u æ**; absent from L-vow (29): **a**. L-vow phones not in Ou's set: d͡ʒ t͡ʃ v.
  - L-vow-only phones in the L-vow training labels (count, % of phone tokens):

    | phone | train_1h | train_10h | train_full |
    |---|---|---|---|
    | æ | 3,258 (11.39%) | 32,250 (11.26%) | 249,787 (11.27%) |
    | i | 1,742 (6.09%) | 17,100 (5.97%) | 132,783 (5.99%) |
    | u | 568 (1.99%) | 6,119 (2.14%) | 47,183 (2.13%) |
    | v | 342 (1.2%) | 3,312 (1.16%) | 26,420 (1.19%) |
    | d͡ʒ | 221 (0.77%) | 2,226 (0.78%) | 17,882 (0.81%) |
    | t͡ʃ | 157 (0.55%) | 1,625 (0.57%) | 11,961 (0.54%) |
    | all phone tokens | 28,612 | 286,441 | 2,216,749 |
- **Tokenizers:** `fa_lex_lg2p` 25 units (blank, `<unk>`, 23 phones), `fa_lex_lvow` 31 units; units = the LM lexicon's
  phones. The two dev/test-only Ou-fixed words (آووکادو, بغلیمون) use `a i u æ`, which no L-G2P training word has:
  they are left out of the L-G2P tokenizer lexicon (no output unit without training data; `<unk>` in validation
  targets only) and listed in `step3_graphs.json`; PER references keep them. BPE: `fa_{1h,10h}_bpe500_id` (new,
  identity normalization, D7), `fa_full_bpe500_id` (round 1).
- **Graphs** (`scripts/round2/step3_graphs.py` -> `results/round2/step3_graphs.json`), all with 21,001 lexicon entries
  (21,000 words + `<unk>` first -> `<unk>` unit): `<tok>__fa_clean` (LM) and `<tok>__flat0` (no LM).
  52 unigrams / 91 bigrams / 111 trigrams / 122 4-grams of the fa_clean ARPA contain a dropped word and are
  skipped by arpa2fst. TLG sizes: L-G2P 105.7 MB, L-vow 123.9 MB, BPE 1h 73.1 MB, 10h 72.6 MB.
- **Labels** (`DATA/lexicon/<lex>/labels/<set>.phn`): the 52 dropped words occur 70 times in train_full (14 in
  train_10h, 0 in 1h) -> `<unk>` in training targets; dev 22 and test 18 word tokens have no pronunciation (left out
  of the PER references).
- **Step 2 features:** 99,515 / 99,515 utterances in 3,545 s, 0 failed, 12 GB; on Drive (`prep/fa/feats`, 15.5 GiB with
  scps; overwritten round-1 scps kept in `gdrive:persian_asr/backup/2026-12-04_prep_fa`). D2 check with
  `--strict-feats`: PASSED (feats.scp and both label sets have exactly the text IDs).

### Step 3 — decisions and tools
- **Kaldi** minimal build on Colab CPU (`scripts/colab/build_kaldi_colab.sh` -> round-1 `build_kaldi_min.sh`):
  - Built OK in 1,233 s on 8 vCPU; cached on Drive (`cache/ubuntu24.04/kaldi_min.tar.gz`, 109 MB + `cat_latgen.tar.gz`).
- **Colab exec stability:**
  - `colab exec` lost its websocket several times while a full-CPU build ran. My guess: the VM's Jupyter server
    was starved.
  - Fix in `cx.sh`: background jobs run under `nice -n 10`; idempotent actions retry; a background launch never
    starts a second copy.
- **D5 survey** (licences read at the sources 2026-12-04; coverage of the 21,052-word LM vocabulary,
  `scripts/round2/lvow_coverage.py` -> `results/round2/lvow_coverage.json`):

  | candidate | licence | headwords | vocab types | LM tokens | dev in-vocab tokens |
  |---|---|---|---|---|---|
  | KaamelDict (HF MahtaFetrat/KaamelDict) | GPL | 116,609 | 64.33% | 91.48% | 93.76% |
  | WikiPron fas_arab_narrow (Wiktionary) | CC BY-SA (tool Apache-2.0) | 10,728 | 28.22% | 73.82% | 77.79% |
  | WikiPron fas_arab_broad | CC BY-SA | 9,283 | 25.74% | 71.98% | 75.66% |
  | PersianG2P tihudictBIG (PasaOpasen) | code MIT, data Tihu (GPL-3) | 47,149 | 17.47% | 68.99% | 73.19% |

  - Not dictionaries: Homo-GE2PE (MIT code, weights licence not stated), persian-byt5-g2p (GPL-3, trained on
    KaamelDict), espeak-ng (GPL-3).
  - WikiPron narrow mixes dialects and readings (خانه -> `x uː n é`) and uses ~150 symbols. KaamelDict has 31 symbols.
  - **No candidate is both permissive and well covering -> asked the user (deviation from D5). Decision
    (2026-12-04): KaamelDict for covered words + persian-byt5-g2p for the rest.**
  - Both are GPL, so the dictionary and the derived L-vow lexicon stay on Drive and never go into git.
- User approved deleting `gdrive:persian_asr/cache/ubuntu24.04/phonetisaurus_bin.tar.gz` (broken build); deleted.

### Step 4 — GPU runs: benchmark DONE, queue RUNNING (2026-12-04)
- 200-step benchmark `bench_fa_P1-lg2p_10h_s0` (P1 L-G2P 10h, effective batch 128, micro 32): **A100 not available
  (503), ran on L4**. Measured between the step-100 and step-200 checkpoints: **1.2 s/step = 3,000 steps/h** (coarse:
  two checkpoint timestamps). pytest on the GPU: 55 passed, 2 skipped (incl. the CUDA-only CTC-patch test).
- Units: 737.34 -> 727.86 = **9.48 units over 3.28 h**, of which ~2.7 h were idle: the code-push `colab exec` hung on a
  stalled websocket despite `--timeout`. Fixed: hard outer `timeout` on every `colab exec`/`upload` in cx.sh. The
  job itself took 24 min wall (setup + restore + 200 steps + sync). L4 rate seen: 2.73 units/h.
- Units accounting fixed: gpu_run.sh had subtracted the CPU-VM rate (0.85 units) although no CPU VM was alive; it now
  samples at every poll whether another runtime is alive. GPU jobs run one at a time, so balance deltas are per run.
- Estimate (L4, round-1 step counts: 1h ~2,250, 10h ~8,700, full ~37,800 steps; +0.5 h overhead per run):
  10h ~3.4 h, 1h ~1.3 h, full ~13.2 h -> the 9 queued runs ~50 h ~ 145 units; at the step caps (6k/20k/40k) ~75 h
  ~ 215 units. Budget: 20% reserve of 737.36 -> floor 147.5 units, ~580 units usable: fits (adjustment 4).
  A100 is still tried first for each run; its rate is not measured yet (recorded per run in gpu_units.csv).
- Queue (`scripts/colab/queue.sh`, lane A, log logs/queue_A.log), in order: P1-lg2p 10h, S2r 10h, P1-lvow 10h,
  P1-lg2p 1h, S2r 1h, P1-lvow 1h, P1-lg2p full, P0-lg2p 10h, P1-lvow full. The floor is checked before each run.
- **Not queued: P0 full.** D8 says P0 uses round 1's from-scratch schedule (`MONO_RECIPE`, CAT's recipe), which
  exists only for 1h and 10h; a full-size P0 schedule would be a deviation and needs the user's decision.
- Round-1 S2 full re-decode with the 21,000-word graphs: its log-prob arks were not kept on Drive, so it needs a
  short GPU log-prob pass (to be appended to the queue).

### Step 4 — status 2026-12-05 08:30 and the user's decisions of 2026-12-05
- Overnight (queue lane A): P1-lg2p 10h, S2r 10h, P1-lvow 10h, P1-lg2p 1h, S2r 1h, P1-lvow 1h all trained to early
  stopping (units per run in results/round2/gpu_units.csv). S2r 10h was marked "FAILED vm unreachable" by the driver
  only because its final upload hit Drive `rateLimitExceeded` (dev log-prob shards 11/16 on Drive) and the VM then
  stopped answering; training and checkpoints were complete. Its dev log-probs were recomputed in the decode-only
  job fa_decode_extra1_s0 (L4, 2026-12-05), upload verified.
- P1-lvow 1h: best step 304 of 2,232 (run_info.json). It was not missing: my listing command was cut off by a
  120 s tool timeout ("Terminated" in that output). Both 1h phoneme runs peaked early (304 and 368 steps).
- Running: P1-lg2p full (A100, since 05:59). The queue was stopped after it (user: score the finished runs and fix
  the Drive uploads before more training is queued).
- **User decisions 2026-12-05:**
  - **P0 schedule = S1's at every size:** 1h/10h use CAT's from-scratch recipe as S1-mono did; full uses S1-full's
    schedule (Adam 3e-5, effective batch 128, 40k step cap, same early stopping), so P0 full differs from S1 full
    only in its units (scripts/train.py). P0 full is queued after P1-lvow full.
  - A100 first for the remaining runs (time matters more than units).
  - Drive: outputs packed into tar files (log-probs as decode*/<set>/ark.tar, scoring outputs as
    scoring_r2_*.tar), rclone `--tpslimit 8 --retries 10` with retries and backoff (scripts/colab/drive_io.sh); the
    driver checks the uploaded files (count and sizes, against a manifest written on the VM) on Drive before it
    releases a runtime, re-uploads on a mismatch and releases after 3 failed re-uploads
    (scripts/colab/verify_upload.py, gpu_run.sh). First use: fa_decode_extra1_s0, 196/196 files verified.
  - Requested diagnostics: dev PER of P1-lg2p 1h at step 0 (Whistle-small with the reused phone rows: 24 rows
    loaded, pʰ copied from p, 0 random; the init is rebuilt from the seed and checked against the run's
    init_report.json) and at its single best checkpoint (step 368).
- Scoring (CPU runtime cpu0, scripts/colab/score_job.sh): batch a = the five finished runs (10h first); batch b =
  S2r 10h, the P1-lg2p 1h step-0/best-1 PER, round-1 S2 full re-decoded with the 21,000-word graphs.

### Drive duplicates (user-approved procedure, 2026-12-05 13:45)
- Whole tree `gdrive:persian_asr` listed with sizes, times and MD5 (2,471 files): 2 duplicated names, both in
  exp/fa_P1-lg2p_full_s0/check/ (written by the old driver): checkpoint.044e26230s.pt (2 copies, 1,080,312,613 B,
  11:03:28, md5 ab6d5e95...) and checkpoint.047e28060s.pt (2 copies, 1,080,312,613 B, 11:23:51, md5 6417f913...).
  Both pairs byte-identical -> one copy of each kept with `rclone dedupe --dedupe-mode skip` (removes only copies with
  identical hashes; this rclone 1.60 has no mode named "identical"); deleted copies go to the Drive trash. No copies
  differed, so nothing went to _quarantine/. Re-listed: 7 files, no duplicates. No other duplicates on Drive.
- P1-lg2p full units: logged 65.6 includes overlapping runtimes; corrected to 60.74 = 6.334 h x 9.59 units/h (A100
  rate while alone), cross-checked 60.2-61.3 from the balance delta minus the overlapping jobs (gpu_units.csv).
- P1-lg2p full log-probs (uploaded loose by the old driver): downloaded with rclone's MD5 check, `rclone check`
  against Drive, full read of every shard (scripts/round2/check_logprobs.py) before scoring.

### Step 5 — hand-check: audio and scoring conventions (user, 2026-12-05)
- Audio: the 100 clips are exported to Drive `persian_asr/handcheck_audio/<id>.mp3` (scripts/colab/handcheck_audio.sh:
  the CV 27.0 archive is downloaded again, 11.2 GB, only the 100 clips extracted, upload MD5-checked, archive deleted);
  handcheck_100.csv gets a column `audio_file` (= handcheck_audio/<id>.mp3). Columns now: id, audio_file, transcript,
  lg2p, lvow, corrected (same 100 utterances, seed 20261205).
- **Scoring conventions** (scripts/round2/score_handcheck.py):
  - `corrected` is written in L-vow's phone set (29 phones, tie-bar t͡ʃ d͡ʒ, pʰ as in the lexicons) and is what the
    speaker actually said in the audio, not a dictionary pronunciation.
  - L-G2P's phones are mapped onto that set before comparing (t ʃ / d ʒ -> one affricate; the tie bar is notation
    only); spelling-only differences are not errors. A typed p is read as pʰ, an ASCII g as ɡ.
  - Ezafe: the user appends e to the end of the word that carries it, inside that word's | segment. It is detected
    as the e beyond the L-vow pronunciation (after a vowel: "j e"), scored as `ezafe` and removed before the rest of
    the word is scored. A word-final e that L-vow wrongly lacks is indistinguishable from an ezafe.
  - A word prefixed with "?" is excluded from all rates (both lexicons); their number is reported.
  - Per lexicon: label error rate = errors / corrected phones x 100, overall and by type: missing short vowels
    æ/e/o, j vs i, o vs u/v, ezafe, other (sub + del + ins). As in step 0 (persian_asr.label_errors), a reference
    short vowel aligned to any other phone counts as a missing short vowel (e.g. L-G2P's word-final h for ه
    where the speaker said e).
  - Utterances with an empty `corrected` are counted as not checked; a segment-count mismatch makes the utterance
    unscorable (listed).

### Step 4/5 — user decisions 2026-12-05 (second message) and status
- **LM weight grid:** one dev grid for every system (S2 rerun, round-1 S2 re-decodes, all P1/P0): 0.5-1.5 step 0.1
  (decode_r2.py; `--stage lm` re-sweeps only the LM rows). If any system's best weight is at an edge, the grid is
  widened for all. The scored runs are re-swept on CPU (the first sweeps used 0.2-0.9 extended by 0.2: P1-lg2p 10h
  and P1-lvow 10h both chose 1.1; S2 full 0.6).
- **No-LM column kept**, explained in REPORT.md; S/D/I columns added to every text row; split-word analysis and 10
  examples for both P1 10h systems (scripts/round2/analyze_r2.py splits).
- **Headline 10h table** on the same grid and graphs (S2 rerun vs P1 L-G2P vs P1 L-vow) and an error comparison
  S2 rerun vs P1 L-vow (segmentation / OOV / homophone / colloquial / other; analyze_r2.py compare).
- **Queue lane B** (armed; starts when the P1-lg2p full driver exits): P1-lvow full, P0-lg2p 10h, **P0-lvow 10h
  (new, approved; same from-scratch schedule as P0-lg2p 10h)**, P0-lg2p full (S1-full schedule). A100 first,
  reserve check, MD5-verified uploads.
- **Step 5: handcheck_100.csv DONE** -> Drive `persian_asr/handcheck/handcheck_100.csv` (+ README.txt):
  100 random test utterances (seed 20261205), 674 words, every word has a pronunciation in both lexicons; columns
  id, transcript, lg2p, lvow, corrected; phones per word separated by " | " (checked to equal labels/test.phn).
- Data integrity: 6/16 S2r 10h test log-prob shards on Drive were zero-filled with the right size (written just
  before the 2026-12-04 VM failure); fixed by full-read validation before reuse and MD5 upload verification;
  recomputed in fa_decode_extra2_s0.
- Round-1 S2 full re-decoded with the 21,000-word graphs (old grid): LM dev 22.68 / test 32.18 WER, the same as
  round 1 with 21,052 words to two decimals.

### Step 1 — re-score S1/S2 with the D9 metrics (Colab CPU): DONE
`scripts/round2/rescore_d9.py` -> `results/round2/d9_subword.csv` (restored hypotheses; no retraining or re-decoding).
- WER and CER equal results.csv. WER with ZWNJ->space equals round 1's ZWNJ-insensitive WER.
- New: segmentation-free CER. Test, LM-decoded: S2 1h 34.86, 10h 15.94, full 12.35; S1 1h 94.01, 10h 62.92,
  full 29.61 (standard CER 35.56 / 16.86 / 13.09 and 94.08 / 63.28 / 30.20).

Deadline: short results report to Prof. Zhijian Ou around **2026-12-10**.
Rule: no number is reported unless a run produced it; failed runs are reported as failed.

## 2026-11-25: moved off Colab
Colab setup failed in the CAT install cell (the KenLM wheel build; fix pushed in 4c7aedc but never confirmed on Colab).
The user reserved an RTX 6000 server at UChicago; work continues there with Claude Code running on that machine.
See `HANDOFF.md` for the full brief. The Colab notebook stays in the repo for reference; server entry points replace it.

## 2026-11-25: UChicago server (Chameleon bare-metal lease, ends 2026-11-29; cannot be extended)

**Machine (surveyed):** 1x Quadro RTX 6000 24 GB (Turing, sm_75, no bf16), driver 545.23.08 / CUDA 12.3, Ubuntu 22.04,
2x Xeon Gold 6126 (48 threads), 187 GB RAM, one 223 GB SSD (no scratch; disk is wiped when the lease ends), passwordless sudo,
no conda/Slurm/modules. HF, GitHub, PyPI, MDC reachable (HF ~100 MB/s, MDC ~140 MB/s).
**Persistence:** code -> GitHub branch `worktree-server-pipeline`; data/checkpoints -> Google Drive via `scripts/sync_drive.sh`
(rclone remote `gdrive`, user sets it up). Raw CV is not copied (MDC re-download takes ~2 min).

**Environment (verified):** Python 3.12 venv via uv (MDC SDK `datacollective` 0.8.1 needs >= 3.11), torch 2.14.1+cu126
(runs on driver 545, includes sm_75), CAT @2340970f04 + stubs + `scripts/patch_cat.py`, KenLM bins, Kaldi minimal build
(`scripts/build_kaldi_min.sh`: **built OK in 26 min with 46 jobs, 443 MB after shrink**; first confirmed run of the final script).
`pytest`: all pass (27 old + 16 new), incl. whistle-small English->IPA on CPU and on GPU (identical output).
Full recipe: `scripts/setup_server.sh`.

**GPU benchmark (random input, fp16, whistle-small Conformer, V=500):** bs128 x 5 s: 0.58 s/step, 16.4 GB;
bs64 x 10 s: 0.66 s/step, 17.0 GB; bs96 x 10 s: OOM. Real CAT training (S2 fa 1h, 32x4 accumulation): **1.25 s per update
incl. per-epoch dev eval** (measured once the CPU load dropped).

### New CAT findings (file:line at CAT 2340970f04)
10. **CTC loss crashes on torch 2.14:** `cat/ctc/train.py:176-178,195` moves labels/lengths to CPU and calls `nn.CTCLoss`
    with CUDA log-probs; torch 2.14 raises "Expected all tensors to be on the same device" (verified with a minimal test).
    Fixed by `scripts/patch_cat.py` (moves them to the logits' device; user approved).
10b. **That first fix exposed a wrong CUDA CTC gradient** (torch 2.14 native kernel, called as CAT calls it: transposed
    non-contiguous log-probs inside fp16 autocast): vs the CPU reference, max abs grad error up to 1.77, norm x120, and
    non-deterministic garbage on padded frames (t >= input length). The first S2 fa 1h run trained with it: dev loss
    fell 30.7 -> 6.78 (step 112) then ROSE to 11.5 (step 304); the reference Polish 1h curve plateaus ~5-6 then falls to
    1.44. Run moved to `exp_invalid/` (not deleted). Patch 2: fp32 + padded frames zeroed via masked_fill + contiguous +
    autocast off -> grads match CPU to 2.75e-6, padded grads exactly 0, deterministic (`tests/test_cat_ctc_patch.py`).
11. **CAT never deletes checkpoints:** every evaluation saves model+optimizer (~1 GB) (`cat/shared/manager.py:374-378`).
    `catrun.Watcher` keeps the best 3 by dev loss + the latest (verified on the sanity run).
12. **DataLoader workers are re-created every epoch:** cost ~30 s per epoch on the loaded box (measured); we use workers=0.
13. **Polish paper LM contains the test sentences:** the 4-gram is trained on `train_pl` = `data/pl/excluded_train`
    (`data/metainfo.json`, `exp/Monolingual/pl/lm/hyper-p.json`), i.e. validated ∪ train minus dev/test *clips*
    (`local/data_prep.sh` stage 1, expect.py), and the LM word list includes all dev/test words (`local/data_prep.sh` stage 3).
    On CV 27.0 pl the same construction puts **73.3% of test sentences into the LM text** (test OOV 2.09% vs 13.70% clean).
    This plausibly explains most of 69.50% -> 8.63% (to be measured: PL 1h decoded with `pl_cat` vs `pl_clean`).
14. `cat/ctc/cal_logit.py:85-104` stores raw logits (CPU, batch 1); we store GPU log_softmax (equivalent for WFST decoding).
15. `prune_shorter: 5` in the Polish LM config drops LM sentences with < 5 words (`utils/data/pack_corpus.py:94`);
    kept for pl LMs, not used for the Persian LM (short CV prompts).

### Data findings (CV 27.0, from MDC)
- **CV 11.0 Polish is not on MDC** (only 27.0) and the HF CV 11.0 mirrors return 401 -> Polish reproduction on CV 27.0 pl.
- **CV 27.0 fa clip TSVs have ZWNJ deleted** from the sentence column ("می‌شد" -> "میشد"; 15,684 recorded sentences,
  2,273 in test); `validated_sentences.tsv` keeps it. We take text from there via sentence_id.
- **Whistle's train convention leaks on fa:** (validated ∪ train) minus dev/test clips puts 97.1% of test sentences and
  53.7% of test clips' speakers into training. Decision (user delegated): **clean pool** = remove clips whose sentence_id,
  normalized text or speaker occurs in dev/test. Data card (`prep/fa/data_card.md`):

| set | utts | hours | speakers |
|---|---|---|---|
| train_10m / 1h / 10h | 169 / 1005 / 10080 | 0.17 / 1.0 / 10.0 | 65 / 135 / 214 |
| train_full | 78005 | 77.7 | 261 |
| dev / test | 10755 / 10755 | 12.64 / 14.77 | 993 / 2850 |

  Leakage of every train subset into dev/test: 0.0% (sentence_id, normalized text, speaker).
  Word LM `fa_clean`: 78,005 lines, vocab 21,052, dev OOV 7.82%, test OOV 10.38%. Latin-script utts flagged (kept):
  train 29, dev 10, test 14; no digit utterances.
- Polish (CAT pool): train_1h 799 utts / 236 spk; dev 10,096; test 10,096. Features: fa 99,515/99,515, pl 20,991/20,991, 0 failures.

### Schedule (identical for S1/S2/PL at a size; user delegated the choice)
lr 3e-5 Adam(0.9,0.98) wd 1e-6, effective batch 128 (32x4), fp16, SpecAugment as in the recipe, filter 10:2000 frames,
eval every epoch on fixed dev_1h, SchedulerEarlyStop(min_step 2000, n_tol 5, gamma 0.5, stop_lr 1e-6), step cap 6k (1h) /
20k (10h), average best 3. Tokenizer BPE 500 per (lang, size), shared by S1/S2.

### Runs
- sanity (S2, 50 utts, lr 3e-5, 400 steps): pipeline ran end to end (pack, train, prune, average, GPU log-probs, greedy,
  LM, TLG, Kaldi lattice decoding), but the model was still in the CTC blank phase (best dev loss 6.66 at step 120;
  47/50 empty hyps; WER 100%). Not a valid overfit test; the real 1h run is used as the check instead.
- fa_S2_1h (first attempt): INVALID, trained with the wrong CUDA CTC gradient (finding 10b); restarted after patch 2.
- fa_S2_1h (restarted 09:39 with patch 2): dev_1h loss 30.7 -> 4.67 (step 304) -> 2.53 (1216) -> 2.23 (1656), still
  improving; shape matches the reference Polish curve. Diagnostic only (not a result): greedy on dev_1h with the
  step-1216 checkpoint gave WER 77.99 / CER 36.22, hypotheses are real Persian text.
- **fa_S2_1h** (done): early stop at step 2248 (best 2016, dev_1h loss 2.12), 53 min train. Test WER/CER greedy
  76.42/32.03, fa_clean LM (w 0.4, tuned on dev) 61.80/35.56; dev greedy 71.80/28.76, LM 53.92/30.32.
  LM lowers WER but raises CER vs greedy (to examine in analysis: OOV words replaced by in-vocabulary words?).
- **fa_S1_1h** (done): never left the blank phase: best dev_1h loss 5.73 at step 320, early stop at 2232. Test WER/CER
  greedy 99.23/94.69, LM 99.25/94.08. Consistent with CAT's Polish mono subword 1h (98.38% WER).
- **pl_PL_1h** (Polish reproduction, CV 27.0 pl, CAT pool): early stop at 2261 (best 2240, dev_1h loss 1.40; paper curve
  min 1.44), 60 min. Test greedy WER/CER 66.44/17.81 (paper: 69.50 with beam 16, no LM). LM `pl_cat` (paper construction,
  73.3% of test sentences in LM text) 15.16/7.88 at w 0.8; `pl_clean` 42.11/19.06 at w 0.7 (paper: 8.63 at w 1.2).
  pl_cat's dev sweep tied at the top of the grid (0.8 = 0.9 = 21.10) -> edge rule fixed to extend on ties; re-decoded:
  w 1.1 gives dev 21.98 (worse), so w 0.8 and the numbers above are final.
- **fa_S2_10h** (done): early stop at 8690 (best 7505, dev_1h loss 0.856), 2.28 h. Test WER/CER greedy 50.56/15.80,
  fa_clean LM (w 0.6) 38.85/16.86; dev greedy 43.11/12.43, LM 29.21/11.91.
- **Tokenizer drops ZWNJ (finding 16):** CAT's SentencePiece tokenizer uses SentencePiece's default nmt_nfkc
  normalization, which turns ZWNJ into a space (`می‌روم` -> `می روم`; 0 of 500 pieces contain ZWNJ). The fa 1h/10h
  models therefore never output ZWNJ; greedy error on the 3,015 test reference words with ZWNJ is 100% (S2 1h and 10h).
  S1 and S2 share the tokenizer, so their comparison is unaffected. `scripts/rescore.py` adds a ZWNJ-insensitive
  WER/CER (ZWNJ -> space on both sides): S2 10h test greedy 50.56 -> 44.55, LM 38.85 -> 35.10; S2 1h test LM
  61.80 -> 58.94 (`results/results_rescored.csv`). Full-data tokenizers use `normalization_rule_name=identity`
  (suffix `_id`; verified: 17 pieces contain ZWNJ, exact round trip on 2,000 training lines).
- **Error analysis S2 (test, `results/analysis_test_*.md`):** with the word LM every OOV reference word is wrong (100%;
  test OOV rate 10.38%), greedy OOV-word error 84.64% at 10h; in-vocabulary word error 28.09% (LM) vs 36.90% (greedy).
  Most frequent substitutions at 10h are colloquial -> formal spellings: رو->را (153), هست->است (55), اون->او (53),
  یه->یک (46), اگه->اگر (45), خب->خوب (32); plus می -> می‌کند (space vs ZWNJ in the references themselves).
  Ezafe-marked reference words: only 40 in test (too few to conclude).
- **fa_S1_10h** (done): early stop at 9401 (best 9164, dev_1h loss 3.29; plateau: 3.49 at 6.2k, LR halved 4x),
  2.42 h. Test WER/CER greedy 89.55/56.75, LM (w 0.3) 83.26/63.28; ZWNJ-insensitive LM WER 81.71.
- Full-data queue (tmux `fullq`): S2 fa full started 22:17 with tokenizer `fa_full_bpe500_id` (keeps ZWNJ),
  check_freq 610; then S1 fa full. (~11 min lost: `tmux has-session -t queue` prefix-matched `queue2`, which waited
  on itself; run_queue.sh now uses `-t =name`.)
- **fa_S2_full** (done 2026-11-26 07:37): early stop at 37820 (best 25010, dev_1h loss 0.634), 9.13 h (0.87 s/update).
  Test WER/CER greedy 34.97/11.05, LM (w 0.6) 32.18/13.09; dev greedy 25.32/7.43, LM 22.68/8.48. ZWNJ-insensitive test
  WER greedy 32.71, LM 29.33. Identity tokenizer works: greedy ZWNJ-word error 100% (10h) -> 57.48%.
- **fa_S1_full** (done 2026-11-26 17:37): STEP CAP at 40260 (best 35380, dev_1h loss 1.577; 1.63 at 28.7k -> 1.59 at
  38.4k, LR 3.75e-6), 9.74 h. Test WER/CER greedy 63.77/29.14, LM (w 0.4) 52.73/30.20; dev greedy 53.02/23.02,
  LM 40.90/22.33. ZWNJ-insensitive test WER greedy 61.93, LM 50.50.
- **All planned runs (S1/S2 at 1h, 10h, 77.7h + Polish reproduction) are done.** GPU idle since 17:37 on 2026-11-26.
- **Drive backup (2026-11-27):** user configured rclone remote `gdrive`; `sync_drive.sh --essentials` uploaded 3.15 GB;
  `rclone check` = 1,364 matching files, 0 differences (only the live sync log itself failed to copy; sync logs now
  go to ~/sync_logs outside the synced tree).

### S1-mono: S1 with CAT's own from-scratch recipe schedule (2026-11-27, user request)
CAT Polish monolingual subword configs (`egs/cv-lang10/exp/Monolingual/pl/`):
- `Mono._subword_1h`:
  - Adam lr **1e-5** (`config.json:31`), betas (0.9, 0.98), wd 1e-6 (`config.json:29-36`).
  - SchedulerEarlyStop min_step 2020, n_tol 5, gamma 0.5, stop_lr 1e-6 (`config.json:21-26`).
  - Batch **80** (`hyper-p.json:25`), check_freq 10 (`hyper-p.json:26`).
- `Mono._subword_10h`: same, except lr **3e-5** (`config.json:31`), batch **160** (`hyper-p.json:25`), check_freq 51
  (`hyper-p.json:26`).
- Both:
  - No warmup; no step/epoch budget, early stopping only.
  - Reference runs: ~2.2k (1h) and ~15k (10h) updates on 1x RTX 3090, "10 hours" each (`readme.md:16`, monitor.png).
  - Reference WERs with LM: 98.38 (1h) and 59.43 (10h) (`readme.md:52`).
- **Note:** at 10h CAT's from-scratch lr equals our shared lr (3e-5); the difference is batch 160 vs 128 and min_step
  2020 vs 2000. Only 1h really differs (lr 1e-5, batch 80).

Our settings (`catrun.MONO_RECIPE`, system `S1mono`): those values; micro-batches 20x4 (1h) and 32x5 (10h).
- check_freq = 1 epoch of our data (13 / 63 steps), since CAT's 10 / 51 are ~1 epoch of its Polish set.
- Data, tokenizer, normalization, dev_1h, LM and decoding are unchanged. Safety caps 6k / 20k were not reached.
- Estimated before starting, from the old S1 10h at 0.93 s/update: ~1.16 s/update for 10h. Measured: 1.11 s/update.

| run | final / best step | best dev_1h loss | stop | train time | test greedy WER/CER | test LM WER/CER (w) | LM WER ZWNJ-ins. |
|---|---|---|---|---|---|---|---|
| fa_S1mono_10h | 8064 / 7938 | 3.390 | early stop | 2.55 h | 90.06 / 59.41 | 84.90 / 64.18 (0.2) | 83.48 |
| fa_S1mono_1h | 2327 / 988 | 5.760 | early stop | 0.61 h | 99.24 / 94.67 | 99.24 / 94.05 (0.2) | 99.27 |
| (old) fa_S1_10h | 9401 / 9164 | 3.293 | early stop | 2.42 h | 89.55 / 56.75 | 83.26 / 63.28 (0.3) | 81.71 |
| (old) fa_S1_1h | 2232 / 320 | 5.728 | early stop | 0.91 h | 99.23 / 94.69 | 99.25 / 94.08 (0.2) | 99.28 |

- Dev: S1mono 10h greedy 86.67/55.54, LM 80.03/59.63; S1mono 1h greedy 98.67/94.18, LM 98.45/93.46.
- **Conclusion:** CAT's own from-scratch schedule does not improve S1; it is slightly worse at 10h and identical at 1h.
  S1's weakness comes from training from scratch on little data, not from the shared schedule.
- Both S1mono runs chose LM weight 0.2, the bottom of the 0.2-0.9 grid; the sweep extends only upward, so lower
  weights are untested.
- Both runs were synced to Drive automatically after decoding (queue.log: SYNCED 14:26 and 15:27).
- `REPORT.md` now shows both S1 variants (S1-shared, S1-mono) and states that each mode uses its own recipe schedule.
- Queue (tmux `queue`, `scripts/run_queue.sh`): S2 fa 1h -> S1 fa 1h -> PL pl 1h -> S2 fa 10h -> S1 fa 10h, each
  followed by decode_eval (fa: LM fa_clean; pl: pl_cat and pl_clean). Log: ~/persian_asr_data/logs/queue.log.
  Estimated worst case (step caps, 1.3-1.4 s/update): ~18.5 GPU-h -> done ~Nov 26 morning; then full-data runs if time.

## Next steps (2026-11-25)
1. User: set up the rclone remote `gdrive` (`rclone config`), then `bash scripts/sync_drive.sh` before 2026-11-29.
2. After each run: check `results/results.csv` (decode_eval appends rows); after S1/S2 10h: `scripts/analysis.py`, REPORT.md.
3. If time remains after the 10h runs: S1/S2 on train_full (77.7 h; ~610 updates/epoch, cap 40k).

## Status (2026-11-24)

| Step | State |
|---|---|
| Plan | written (see below and the conversation); open questions listed at the end |
| `00_setup.ipynb` | built; executed end to end locally on CPU with `google.colab` faked (cold and warm cache). **Not yet run on Colab.** |
| `01`–`06` | not started |

Numbers so far: none (no ASR runs yet).

## What was verified locally (CPU, Ubuntu 24.04, Python 3.12, torch 2.15.0+cpu)

- CAT @ `2340970f04` installs without its CUDA extensions; `import cat, cat.ctc.train` works
  (with import-only stubs, see below).
- `THU-SPMI/whistle-small` @ `83add32935`: `best-3.pt` has 488 tensors and 90.01 M params; the classifier
  is `(75, 512)`, i.e. 75 IPA units. It loads strictly into CAT's `ConformerNet` (14 cells, hdim 512, vgg2l, 4 heads, kernel 15).
- **Front-end check:** whistle-small greedy-decodes two LibriSpeech English utterances into correct-looking IPA
  (`m ɹ k w ɪ l t ə ɪ z ð i ə p ɑ s l ...` for "MISTER QUILTER IS THE APOSTLE ...").
  This needs Kaldi int16-scale input (`wave * 32768`); with [-1, 1] input the output is 100% blanks.
- KenLM binaries and the Python module build; a tiny 3-gram trains, binarizes and scores.
- `make_s2_init` swaps only the classifier, keeps all other 486 tensors bit-identical, and loads strictly.
- Notebook 00: cold cache took 3 min 12 s (CAT install 124 s, KenLM 33 s). Warm cache took 1 min 35 s (CAT 20 s, KenLM 4 s).
- `pytest`: 25 passed (2 tests need `WHISTLE_SMALL_DIR` and `LIBRI_DUMMY_PARQUET`).

## Findings in CAT that affect the instructions (file:line at CAT `2340970f04`)

1. **AMP is fp16 only.** `cat/shared/manager.py:29,280,533` use `torch.cuda.amp.autocast` + `GradScaler(enabled=args.amp)`
   and have no bf16 switch. The instructions ask for bf16 on A100/L4. Proposal: fp16 on every GPU (what the Whistle
   recipes used, `"amp": true`), which also keeps runs comparable across GPUs. **Needs your OK** (the alternative is patching CAT).
2. **`torch.load` and PyTorch ≥ 2.6.** CAT calls `torch.load` without `weights_only` (`cat/shared/manager.py:298,305`,
   `cat/shared/coreutils.py:546`); the default is now `weights_only=True`, which rejects Whistle and CAT checkpoints
   (verified). Fix without touching CAT: `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` in every notebook.
3. **Compiled extensions.** `import cat` imports `cat.lm` → `gather` and `cat.rnnt` → `warp_rnnt` (`cat/__init__.py:4-8`,
   `cat/lm/train.py:17`); `cat/ctc/train.py:19` imports `ctcdecode`. ctcdecode does not compile with recent PyTorch:
   torch headers need C++20, and its bundled OpenFST 1.6.7 fails under C++20 (verified). None of the three is *called*
   on our CTC path: ctcdecode is used only with `--eval-error-rate` (`cat/ctc/train.py:70-76`), and only by `cat.ctc.decode`.
   We use import-only stubs that raise if called (`third_party/cat_ext_stubs`). Consequence: CAT's stage-4
   "WER without LM" (`cat.ctc.decode`, beam 16, no LM) is not available; we report greedy CTC.
4. **S2 initialisation.** `init_model` is loaded with strict shapes (`cat/shared/manager.py:303-318`); the
   Polish subword fine-tune recipe points at a pre-made `mul10_phone_best-3_bpe_pl.pt` whose creation script is not in
   the repo (`local/tools/unpack_mulingual_param.py` only handles lexicon/phone tokenizers). We write it with
   `persian_asr.whistle.make_s2_init`: all encoder weights from whistle-small, a new `Linear(512, V)` classifier
   (PyTorch default init, seeded), and no optimizer state.
5. **Training set convention.** cv-lang10 trains on `validated ∪ train` minus dev/test, not on CV's official
   `train.tsv` (`egs/cv-lang10/local/data_prep.sh` stage 1). This matters for "official splits". **Needs your decision.**
6. **LM weight.** The Polish readmes report FST-decoded WER at lm weights 1.2 and 1.9, but `run.sh` stage 7 only
   sweeps 0.8/0.9/1.0 on **test**. We will tune the LM weight on **dev** only and then apply it to test.
7. **Hyperparameters differ between from-scratch and fine-tune** in the Polish recipes (e.g. 1h: mono lr 1e-5,
   batch 80, min_step 2020, n_tol 5, check every 10 steps; fine-tune lr 3e-5, batch 128, min_step 140,
   n_tol 20, check every 7 steps). That conflicts with "same budget and early-stopping rule for S1 and S2", so a
   single rule is proposed (see plan).
8. **Cost of the reference runs** (`monitor.png` + readmes): pl fine-tune 1h ≈ 3.5k updates, 10h ≈ 15k updates
   (batch 128), 3 h on 2× RTX 3090 each; mono 1h ≈ 2.2k updates (dev loss stays ≈ 6, i.e. no learning;
   98.38% WER), mono 10h ≈ 15k updates (batch 160), 10 h each.
9. Features: 80-dim Kaldi fbank, 16 kHz, no CMVN (`egs/cv-lang10/local/data_prep.sh:111,123-133`). We use
   `torchaudio.compliance.kaldi.fbank` on int16-scaled audio with dither 0 (Kaldi's default dither is 1.0).

## Dev-machine-only issue

PyTorch 2.15 CPU (oneDNN) crashes with SIGFPE on a plain 3×3 `Conv2d` with a 1×1×500×80 input on AMD EPYC 9534.
Not our code, and it doesn't affect Colab (cuDNN). Tests disable oneDNN (`tests/conftest.py`).

## Next steps

1. You run `00_setup.ipynb` on Colab (QUICK) and paste the summary → I fix anything and size the batch plan.
2. Kaldi (`scripts/build_kaldi_min.sh`): local results so far:
   - Kaldi's bundled OpenBLAS 0.3.13 fails with gcc 13 on AVX-512 → switched to Ubuntu's libopenblas (static).
   - System `lapack.h` adds hidden Fortran string-length args that Kaldi's wrappers don't pass → private header copy
     with `LAPACK_FORTRAN_STRLEN_END` undefined.
   - With both fixes: OpenFST + Kaldi `bin fstbin latbin` + CAT `latgen-faster` **built OK**. OpenFST took 25 min on
     2 cores; `src` took 3,276 CPU-s (≈30 min on 2 vCPUs).
   - The unshrunk tree is 12 GB, so I added a whitelist shrink step and `lmbin` (for `arpa2fst`). The clean rebuild
     with that final script was **killed by the dev machine (low memory), so the final script is untested**.
     It is opt-in (`BUILD_KALDI=True, QUICK=False`) and not needed before notebook 01.
3. `01_reproduce_polish.ipynb` (needs CV Polish + decisions below).

## Open questions for you

See the end of the plan in the conversation (Colab plan, Drive capacity, GitHub, splits, fp16, S1/S2 schedule).

### LM-weight grid widened to 0.1-1.5 for ALL systems (2026-12-05 ~15:40)
- S2 rerun 10h dev sweep on the 0.5-1.5 grid (cpu0, fa_score_f_s0): 0.5 29.97 | 0.6 30.02 | 0.7 30.30 | 0.8 30.80 |
  0.9 31.49 | 1.0 32.53 | 1.1 33.89 | 1.2 35.52 | 1.3 37.42 | 1.4 39.41 -> best at the lower edge (0.5). As agreed, the
  grid is widened downward for ALL systems: 0.1:1.5:0.1 (decode_r2.py LMWTS). Every system's best weight will be
  reported on this final grid; if a best lands at 0.1, widen again.
- decode_r2.py cached_fst_decode: a weight already decoded in an earlier sweep is reused (hyp newer than every log-prob
  shard and the graph, one line per utterance), so only 0.1-0.4 are new; score_job.sh restores those hyps from the
  run's scoring_r2_{score,lm}.tar on Drive.
- Jobs: cpu3 (new) fa_score_i_s0 = P1-lvow 10h, P1-lg2p 10h, P1-lg2p 1h (lm stage); cpu0 after job f -> fa_score_j_s0 =
  S2r 10h, S2 full; cpu2 after jobs g, h -> fa_score_k_s0 = P1-lg2p full, S2r 1h, P1-lvow 1h. The S2r-vs-P1-lvow error
  comparison is redone on the final best weights.
- P1 L-G2P full log-probs verified before scoring (cpu2, fa_score_h_s0): rclone 0 differences vs Drive MD5;
  check_logprobs.py full read: dev COMPLETE, test COMPLETE -> LOGPROBS_VERIFIED; scoring running.
- Lane B: P1-lvow full on A100 since 12:32, epoch 25 (~14.6k steps) at 15:35. Balance 589.55 at 15:32.

### Status 2026-12-06 06:15
- Widened grid (0.1-1.5) done for 6 systems; best dev weights, none at an edge: S2r 10h 0.5 (0.4 30.25 / 0.5 29.97 /
  0.6 30.02), S2 full 0.6, P1-lg2p 10h 1.1, P1-lvow 10h 1.1, P1-lg2p 1h 1.0 (jobs i, j). P1-lg2p full: best 1.1 on
  0.5-1.5 (job h); 0.1-0.4 pending. Unchanged best weights, so the S2r-vs-P1-lvow comparison of 16:35 (S2r 0.5,
  P1-lvow 1.1) is already at the final weights.
- Some sweeps logged "reusing" for 0.2-0.4: hyps from the earlier (pre-decision) sweep restored from the scoring
  tars, accepted only because newer than every shard and the graph and covering every utterance.
- All three CPU runtimes disappeared overnight (Colab reclaimed them); job g (S2r 1h, P1-lvow 1h) was lost unfinished,
  job k never started.
- User 2026-12-06: run the remaining scoring on the GPU instance (better CPUs), not on separate CPU runtimes. Job
  fa_score_l_s0 runs niced on the lane-B L4 (12 vCPU) next to P0-lg2p full training: S2r 1h, P1-lvow 1h,
  P1-lg2p full (lm, 0.1-0.4), P0-lg2p 10h, P0-lvow 10h.
- Lane B overnight: P1-lvow full DONE 18:20 (A100, 5.817 h, ~57.79 units, upload verified); P0-lg2p 10h DONE 21:02
  (A100, 2.296 h, ~22.27); P0-lvow 10h DONE 01:29 (L4, A100 unavailable, 4.188 h, ~11.59); P0-lg2p full on L4 since
  01:57 (A100 "Service Unavailable" x3), epoch 19 at 06:10. Balance 513.10.

### Speed-ups (user, 2026-12-06 14:41)
- Scoring moved off the L4 (jobs l, m stopped; training affinity reset to all 12 CPUs): P0-lg2p full back to
  1.19 s/batch (1.50 pinned, 2.29 unpinned, 1.15 alone). The S2r 1h hyps finished on the L4 (no-LM dev+test, dev LM
  0.1-1.0) were uploaded as exp/fa_S2r_1h_bpe500_id_s0/scoring_r2_partial.tar (MD5 checked) and are reused.
- Three CPU runtimes, by priority: cpu0 fa_score_n_s0 = S2r 1h, P1-lg2p full (lm); cpu2 fa_score_o_s0 = P1-lvow 1h,
  P0-lvow 10h; cpu3 fa_score_p_s0 = P1-lvow full, P0-lg2p 10h.
- Sweep early stop (decode_r2.py early_stop): upward from 0.1; stop once dev WER has risen for 3 consecutive weights
  after the lowest value so far; the rest of the 0.1-1.5 grid is logged "skipped, past minimum" (scores_r2.json
  skipped_past_minimum). Best at 0.1 -> widen downward. No-LM decodes are also reused when already present.
- gpu_units.csv: P1-lvow full 55.79, P0-lg2p 10h 22.02, P0-lvow 10h 11.43 (runtime x measured solo rate; CPU runtimes
  overlapped).

### Status 2026-12-07 ~06:10: all runs trained; 11 of 12 scored; bootstrap CIs; L-vow description
- Lane B finished: P0-lg2p full DONE 19:30 (L4, 17.558 h, 47.93 units = runtime x 2.73, logged 50.23 with CPU
  runtimes overlapping; upload verified). No GPU runtime is running.
- Scoring (CPU): S2r 1h, P1-lg2p full (lm), P1-lvow 1h, P0-lvow 10h, P1-lvow full, P0-lg2p 10h all OK (jobs n, o, p).
  P0-lg2p full: log-probs verified (rclone 0 differences; check_logprobs.py now unpacks ark.tar first: dev, test
  COMPLETE), scoring on cpu3 (fa_score_q_s0). Greedy PER dev 12.94 / test 17.45.
- results/round2/results_r2.csv = merge of the 12 per-job CSVs (scripts/round2/merge_results.py, newest row per
  run/set/decoding wins); checked against each run's scores_r2.json: every LM row on 0.1:1.5:0.1, weight and WER
  equal, no best at an edge. Best weights: S2r 10h 0.5, S2r 1h 0.5, S2 full 0.6, P1-lg2p 10h 1.1 / 1h 1.0 / full 1.1,
  P1-lvow 10h 1.1 / 1h 1.1 / full 1.1, P0-lg2p 10h 0.7, P0-lvow 10h 0.8.
- Bootstrap CIs (scripts/round2/bootstrap_ci.py, 1,000 utterance resamples, seed 20261207; results/round2/
  bootstrap_ci.{json,md}); headline tables results/round2/headline_r2.md (scripts/round2/headline_r2.py). The
  S2r-vs-P1-lvow comparison (analysis_compare_*) is at the final weights (its S+D+I equal the test LM rows).
- L-vow description: results/round2/lvow_description.md. The bootstrap CIs and the L-vow description were not found
  among earlier requests in this session; spec chosen as stated to the user (2026-12-06).

## Chameleon lease (2026-12-07 to 2026-12-10 00:46 UTC): setup, P0 L-G2P full scoring, seed variation
Instruction 2026-12-07: **no Colab** (this VPS has the GPU). Branch `lease-seeds` (worktree of `round2`); all scripts in `scripts/lease/`.
Lease (instance metadata `vendor_data2.chameleon`): site CHI@UC, **lease_end 2026-12-10T00:46:00 UTC**, started 2026-12-07 00:10; the disk is wiped at the end.

### A. Setup (done 2026-12-07 ~08:15 UTC)
- Machine: 1x Quadro RTX 6000 24 GB (Turing, sm_75), driver 560.35.05 / CUDA 12.6 (nvcc 12.6.85), 2x Xeon Gold 6126 = 48 threads, 187 GB RAM,
  one 223 GB SSD (188 GB free at start), Ubuntu 22.04, passwordless sudo available but **not used** (rule: nothing outside the home directory).
- No sudo/apt: build dependencies (cmake, OpenBLAS/LAPACKE, automake, sox, gfortran, boost, ...) are `apt-get download`ed and unpacked into
  `~/sysroot` (`scripts/lease/env.sh`); `build_kaldi_min.sh` got a `SYSROOT` variable for that. Python 3.12 venv `~/venvs/asr` (uv), torch 2.14.1+cu126,
  CAT @2340970f04 + `scripts/patch_cat.py`, KenLM, webdataset (`scripts/lease/setup_py.sh`).
- Kaldi minimal build (`tmux kaldi`, 40 jobs): OK in ~11 min (finished 07:25 UTC).
- Restore from Drive (`scripts/lease/restore.sh`, filters `restore_p{1,2}.filter`): phase 1 = features, 1h/10h/full lists, lexicons, LM, tokenizers, graphs,
  handcheck, round-2 run dirs with log-probs (ark.tar), 34 GB, finished 07:55; phase 2 = checkpoints of P0/P1/S2r/S2-full runs, 52 GB, finished 08:12.
  The loose S2r-10h dev shards (incomplete next to a verified ark.tar) and old S1/S2 round-1 checkpoints were not restored.
  **MD5**: phase 1: `rclone check` 835/835 files match Drive, 0 differences (`~/joblogs/md5_p1.combined`); phase 2: 52/52 checkpoint files match Drive, 0 differences (`~/joblogs/md5_p2.combined`).
- Restored `prep/fa/*/feats.scp` pointed at `/root/persian_asr_data` (Colab): rewritten **in this machine's copy only** to `/home/cc/persian_asr_data`
  (`scripts/lease/fix_scp.sh`; originals kept as `feats.scp.colab`). **Never sync `prep/` back to Drive from here.**
  Likewise `run_info.json` holds `/root/.../tok/x.tknz`: `decode_r2.py` now takes the tokenizer by file name from `$DATA/tok`.
- pytest (`scripts/lease/run_tests.sh`, with Whistle-small and the LibriSpeech dummy parquet): **59 passed, 0 skipped**, incl.
  `test_cat_ctc_patch.py::test_patched_ctc_grad_matches_cpu` on the GPU (fp32 CTC) and the new `test_cat_seed_patch.py`.

### Seed variation: CAT patch 3 (user decision 2026-12-07)
`cat/shared/manager.py:206`: `BatchDistSampler(...)` is built without `seed`, so the batch order is `randperm(0 + epoch)` for **every** `--seed`
(`cat/shared/data.py:585,665`); `--seed` alone would change only init of new layers, SpecAugment and dropout. Patch 3 passes `seed=args.seed*1000003`
(seed 0 = CAT's original order, so the seed-0 runs stay valid; tests in `tests/test_cat_seed_patch.py`). The seed-0 runs were trained on Colab L4/A100,
seeds 1-2 on the RTX 6000: seed variance is slightly confounded with hardware (state next to mean ± std).

### C. 200-step benchmark (RTX 6000, 2026-12-07 08:00-08:08 UTC)
`scripts/train.py --system P1 --lang fa --size 10h --lexicon lg2p --seed 1 --bench-steps 200` (effective batch 128, micro 32): checkpoints at steps 100 and 200,
**1.0 s/step between them (coarse, the watcher polls every 20 s: about ±0.2 s)**; whole segment 280 s for 200 steps incl. start-up. It ran while the CPU was
loaded by the P0 scoring job (load average ~17). Existing seed-0 runs on L4: 1.25 s/step (10h P1), 1.86 s/step (1h, evaluation every 8 steps).
**Time estimate** (estimate, not a result; seed-0 final step counts x speed): 10h: S2r ~8,060 steps ≈ 2.2 h each, P1 L-vow ~4,500 ≈ 1.3 h, P1 L-G2P ~4,800 ≈ 1.3 h;
1h (not benchmarked: ~2,250 steps x ~1.5 s, i.e. the L4 speed scaled by 1.0/1.25) ≈ 0.9 h each; + log-prob passes: **~14 GPU-h for 10 runs**, ~45 h if every run hit its step cap.

### Commands (all in tmux; record of what is running)
- `tmux kaldi`: `scripts/build_kaldi_min.sh ~/persian_asr_local/tools/kaldi ~/persian_asr_local/tools/CAT 40` (env: `scripts/lease/env.sh`)
- `tmux restore`: `bash scripts/lease/restore.sh`; MD5: `rclone check gdrive:persian_asr ~/persian_asr_data --filter-from scripts/lease/restore_p1.filter --one-way` (and p2)
- `tmux score_p0` (B1, P0 L-G2P full, local CPU, same stage/grid/early stop): `scripts/lease/py.sh scripts/round2/decode_r2.py --run-id fa_P0-lg2p_full_s0 --stage score --results results/round2/results_r2_local_p0lg2p_full.csv`
- `tmux seedq`: `bash scripts/lease/seed_queue.sh` (interleaved: s1 of S2r/P1-lvow/P1-lg2p 10h, then s2, then 1h S2r/P1-lvow s1, s2; failed run -> next)
- `tmux scoreq`: `bash scripts/lease/score_queue.sh` (decode_r2.py --stage score per run, upload + MD5 check)
- `tmux logsync`: `bash scripts/lease/sync_logs.sh` (job logs -> Drive `logs/lease/`, copy only)
- Drive rule used here: `rclone copy` only (nothing deleted). Checkpoints on Drive therefore include every one that existed at a 15-min copy
  (more than best-3 + latest) until the user decides about deleting the pruned ones (asked 2026-12-07).

### B1 P0 L-G2P full scoring
No colab (instruction). Nothing from the Colab job `fa_score_q_s0` (runtime cpu3) was on Drive at 07:56 UTC (no status/log/manifest, no scoring tar);
its state and the secrets on it are unknown from here (no Colab CLI/token on this machine). Scored here instead; log-probs: full-read check of dev and test COMPLETE.
Greedy PER dev 12.94 / test 17.45 = the values the Colab session logged. Results are uploaded with the suffix `_local` so a late cpu3 upload cannot be confused with them.

### E. JSA-SPG preparation (2026-12-07) — plan only, no training
- JSA-SPG code is in CAT master (`egs/JSA-SPG/`, `cat/ctc/train_jsa.py`, `cat/shared/manager_jsa.py`) and also in our pinned commit (both trainer files byte-identical; an earlier version of this note and of the plan wrongly said it was missing). Read from a scratch clone (`~/.claude/jobs/9cfdf36d/tmp/E`, commit bbbcc610).
- `docs/plan_jsa_persian.md` written with file:line citations. Measured: with letters as CTC G2P input, **63.6%** of full-train utterances are CTC-infeasible for L-vow vs **1.46%** for L-G2P; repeating each input symbol 2x leaves 0.17% (`scripts/round2/ctc_len_check.py`, `results/round2/ctc_len_check.json`).
- Compute: only a floor is stated (>= 8.3 GPU-h per JSA run from min_step 30000 at the measured 1.0 s/step); the true JSA step time is unmeasured and needs an approved 200-step benchmark.
- Also this session: REPORT.md/REPORT.pdf (interim, single seed; PDF toolchain in ~/sysroot via `scripts/lease/pdf_deps.sh`, `make_pdf.sh`).

### C. Queue stall and fix (2026-12-07)
- GPU idle **11:47-12:49 UTC**: `seed_queue.sh` uploaded each run before training the next, and Drive uploads had dropped to ~350 KB/s per connection (a 1 GB checkpoint takes ~50 min). Nothing was lost.
- Now three independent tmux jobs: `seedq` (train + log-probs, marks `exp/<run>/TRAINED`), `uploadq` (`scripts/lease/upload_queue.sh`, the only checkpoint uploader; `checkpoint.pt` is copied inside Drive from the identical numbered file), `scoreq` (starts at `TRAINED`).
  Restart: `tmux new -d -s NAME 'bash scripts/lease/{seed,upload,score}_queue.sh > ~/joblogs/{seed,upload,score}_queue.out 2>&1'`.
- `score_queue.sh` logged the exit code of `date` instead of the scoring job (always `rc=0`); fixed.
- Interim seed results (seeds 0 and 1, 10 h, 15:15 UTC): `results/round2/seed_summary.md`. Final pass once all runs are scored: `bash scripts/lease/finalize.sh` (merge, CIs, seed summary, REPORT.md/pdf, checks, Drive copy + MD5), then commit and push.

### C. Disk full and recovery (2026-12-07 20:37 UTC)
- The root disk filled up (an S2 run needs 16-18 GB with log-probs, their tar and lattices; nothing checked the free space). `fa_S2r_1h_bpe500_id_s2` and `fa_P1-lvow_1h_s2` failed at the start of training; scoring of `fa_S2r_1h_bpe500_id_s1` and `fa_P1-lvow_1h_s1` aborted. The six 10h seed runs were already scored and MD5-verified on Drive.
- Recovery: the two failed runs were deleted locally and restarted from scratch (no resume from the truncated checkpoint); the aborted decode was deleted and restarted; the log-probs of `fa_P1-lvow_1h_s1` were recomputed (its checkpoints pass the zip CRC test). Nothing was deleted on Drive.
- New: `prune_local.sh` (after a run is scored and MD5-verified on Drive, its local log-probs and lattices go; Drive keeps `ark.tar`), training waits for 20 GB free, the watcher alerts below 8 GB, packing errors now fail the run. Scoring has 3 lanes.
- Restart everything: `bash scripts/lease/start_queues.sh`, then `LANES=3 bash scripts/lease/watch_health.sh`.

### C. DONE (2026-12-08 01:00 UTC): all 10 seed runs trained (early stop), scored and MD5-verified on Drive
- Tables: `results/round2/seed_summary.md`, per-run rows in `results/round2/results_r2.csv` (132 rows, 22 runs), report: `REPORT.md` / `REPORT.pdf` (82 table checks, 0 mismatches; pytest 59 passed).
- Every ordering asked for holds for all 3 seeds: S2 worse than P1 L-vow at 1 h and 10 h, P1 L-G2P worse than P1 L-vow at 10 h. Not repeated with seeds: L-G2P at 1 h and everything at 77.7 h.
- Open: D (hand-check scoring) waits for the filled `handcheck_100.csv`; E (`docs/plan_jsa_persian.md`) waits for approval, no JSA training was started.

### C2. Second batch of seed runs (user decisions 2026-12-08)
- Queue order (one GPU): `fa_P1-lg2p_1h_s1`, `fa_P1-lg2p_1h_s2`, `fa_S2_full_bpe500_s1`, `fa_P1-lvow_full_s1`; started 2026-12-08 05:33 UTC. Same configs and protocol; each run is scored on CPU when its log-probs are ready.
- `fa_S2_full_bpe500_s1` uses `--system S2` (not S2r): that is the seed-0 command, and at full size it already uses the ZWNJ-keeping tokenizer `fa_full_bpe500_id`. S2 full seed 0 was trained on an RTX 6000, the other seed-0 runs of the table on Colab.
- `scripts/lease/ckpt_sync.sh` (tmux `ckptsync`): every 15 min the run in training is copied to Drive (best-3 + latest checkpoints, a matching checkpoint.list, configs, pkl, log) = everything a resume needs. Log `~/joblogs/ckpt_sync.log`. Free-space checks: training waits below 20 GB, watcher alerts below 8 GB, `prune_local.sh` runs in `uploadq`.
- Restart on this machine: `bash scripts/lease/start_queues.sh`, then `LANES=3 bash scripts/lease/watch_health.sh`. Final pass: `bash scripts/lease/finalize.sh`.

### RESUME ON COLAB (lease ends 2026-12-10 00:46 UTC, the disk is wiped)
Run on the VPS that has the `colab` CLI, from a checkout of branch **`lease-seeds`** (not `round2`: only `lease-seeds` has CAT patch 3, the seeded batch order, without which seed 1 would see seed 0's batch order).
A run is finished if Drive has `exp/<run>/check/best-3.pt` and `exp/<run>/decode/{dev,test}/ark.tar`; it is scored if Drive has `exp/<run>/decode/scores_r2.json`. `gpu_run.sh` restores the run from Drive, resumes from the newest checkpoint, computes the log-probs, uploads, verifies and releases the runtime. Run only the lines that are still needed, one at a time:
```
git fetch origin && git checkout lease-seeds && git pull
bash scripts/colab/gpu_run.sh A100,L4 fa_P1-lg2p_1h_s1     -- --system P1 --lang fa --size 1h   --lexicon lg2p --seed 1
bash scripts/colab/gpu_run.sh A100,L4 fa_P1-lg2p_1h_s2     -- --system P1 --lang fa --size 1h   --lexicon lg2p --seed 2
bash scripts/colab/gpu_run.sh A100,L4 fa_S2_full_bpe500_s1 -- --system S2 --lang fa --size full --seed 1
bash scripts/colab/gpu_run.sh A100,L4 fa_P1-lvow_full_s1   -- --system P1 --lang fa --size full --lexicon lvow --seed 1
```
Scoring on a Colab CPU runtime (`S` = session name; list only the unscored runs):
```
colab new -s S && bash scripts/colab/cx.sh push S && bash scripts/colab/cx.sh secrets S
bash scripts/colab/cx.sh bg S fa_score_seeds2 'bash /content/persian-asr-whistle/scripts/colab/score_job.sh fa_score_seeds2 "fa_S2_full_bpe500_s1|score" "fa_P1-lvow_full_s1|score"'
bash scripts/colab/cx.sh tail S fa_score_seeds2     # when DONE: copy Drive results/round2/results_r2_fa_score_seeds2.csv to results/round2/, then
bash scripts/colab/cx.sh wipe S && colab stop -s S
```
Notes: a resumed run loses the `segments`/wall-time entry of the first machine in `run_info.json` (it is written only at the end of a segment) and is then trained on mixed hardware: say so in the report.
The resume path on Colab was used before for seed-0 runs; resuming one of these lease runs on Colab has not been tested.

### D. Hand-check scoring: how to run it (CPU only, any machine; needs only Python 3.10+ and this repo, no venv, no GPU, no Kaldi)
- Sheet: Drive `persian_asr/handcheck/handcheck_100.csv` (100 utterances; columns id, transcript, lg2p, lvow, corrected). The audio of a row is `persian_asr/handcheck_audio/<id>.mp3` (100 of 100 present). **Correction:** the sheet on Drive has no `audio_file` column, although an earlier note above says so; the scorer does not need it.
- Run: `rclone copy gdrive:persian_asr/handcheck/handcheck_100.csv . && python3 scripts/round2/score_handcheck.py handcheck_100.csv` -> `results/round2/handcheck_scores.{json,md}` and `handcheck_scores_errors.csv` (every word with an error).
  Save the sheet as CSV (UTF-8) with the same column names, not as xlsx.
- Conventions (user, 2026-12-05; also in the header of `scripts/round2/score_handcheck.py`, typing rules in `src/persian_asr/label_errors.py`):
  1. `corrected` = what the speaker actually says in the audio, not the dictionary form, in L-vow's 29 phones: b d d͡ʒ e f h i j k l m n o pʰ r s t t͡ʃ u v x z æ ɒ ɡ ɣ ʃ ʒ ʔ. Accepted shortcuts: p = pʰ, g = ɡ, tʃ = t͡ʃ, dʒ = d͡ʒ.
  2. Phones separated by spaces, words by ` | `, exactly one segment per transcript word; otherwise the utterance is listed as unscorable.
  3. Ezafe: append `e` to the word that carries it (after a vowel `j e`), inside that word's segment. Counted as its own type.
  4. Unsure about a word: start its segment with `?`; it is excluded from all rates and counted.
  5. If the labels are already right, copy `lvow` into `corrected`. An **empty** cell means "not checked", not "correct".
  6. Label error rate = errors / corrected phones x 100 per lexicon, by type (missing æ/e/o, j vs i, o vs u/v, ezafe, other).
- Tested 2026-12-08 on a synthetic copy (corrected = lvow, one added ezafe, one `?` word, two empty rows): L-vow 1 error (the ezafe), 1 word excluded, 2 rows not checked, as planted. These are test values, not results.

### Drive cleanup (user-approved, 2026-12-08 06:25 UTC)
- `scripts/lease/drive_cleanup_plan.py` lists surplus numbered checkpoints of finished runs (keeps best-3, latest, best-3.pt, checkpoint.pt, checkpoint.list and any checkpoint named in results, reports or scoring outputs). 21 finished runs with numbered checkpoints were checked; only one had a surplus.
- Moved to the Drive **trash** (recoverable for 30 days): `exp/fa_P1-lg2p_10h_s1/check/checkpoint.{026e1975s,030e2291s,042e3239s,046e3555s}.pt`, 4 x 1,080,310,781 B = 4.32 GB. List with MD5s: `~/joblogs/drive_cleanup_20261208/plan.tsv` (also on Drive, `logs/lease/`). The 20 files of the run's manifest were MD5-checked again afterwards: all match. Trashed files count against the quota until the trash is emptied.
- `exp/bench_fa_P1-lg2p_10h_s0` (2.2 GB, speed benchmark) was not touched. The 15-min sync leaves surplus checkpoints of the second-batch runs on Drive again.
- `for_mohammad/` on Drive holds `plan_jsa_persian.md` and `REPORT.pdf`; `finalize.sh` refreshes both.

### Drive sync paused (user, 2026-12-08 ~11:50 UTC)
- The 15-min checkpoint copy (`ckptsync`) and the log copy (`logsync`) are stopped; a restart does not start the checkpoint copy unless `CKPTSYNC=1` is set. Until `fa_S2_full_bpe500_s1` finishes, Drive holds an older checkpoint of it (step 15,860 or later).
- `uploadq` still uploads and MD5-checks each run once, after its training has finished. At the end also copy the logs: `rclone copy ~/joblogs gdrive:persian_asr/logs/lease`.
- If a run is still unfinished near the lease end, run `bash scripts/lease/ckpt_sync.sh --once` before 2026-12-10 00:46 UTC (allow 1-2 h: Drive is slow), then use the Colab resume commands above.

### C2. DONE (2026-12-08 23:23 UTC): all 4 second-batch runs trained (early stop, one uninterrupted segment each), scored, MD5-verified on Drive
- No run needs resuming: the "RESUME ON COLAB" section above is kept for reference only.
- Test LM WER: P1 L-G2P 1h 47.34 ± 0.35 (3 seeds); 77.7 h, 2 seeds: S2 32.25 ± 0.11 (32.18 / 32.33), P1 L-vow 32.58 ± 0.01 (32.59 / 32.57). S2 − P1 L-vow at 77.7 h: −0.41 / −0.24, same sign for both seeds, but small and only two seeds.
- `results_r2.csv`: 156 rows, 26 runs; `REPORT.md`/`REPORT.pdf`: 91 table checks, 0 mismatches; pytest 59 passed. Copies on Drive: `results/`, `for_mohammad/`.
- Open: D (filled `handcheck_100.csv`), E (decision on `docs/plan_jsa_persian.md`). The machine is idle; the lease ends 2026-12-10 00:46 UTC.

### E. JSA plan revised (user correction, 2026-12-09)
- The gold bootstrap set comes from the **training pool** only, never from `handcheck_100.csv` (test utterances; using them would leak test data). `handcheck_100` is only for measuring lexicon label error (step D).
- `docs/plan_jsa_persian.md` sections 2.1-2.2: about 100 training utterances, selected (R) at random with a fixed seed or (F) with the recipe's `select_seq_via_phn_freq.py` on the L-vow phone strings of `train_full` (short vowels first; this is how the paper chose its set); labelled by listening with the hand-check conventions. Arm 1 = the paper's lexicon-free method (S2P on the gold set -> pseudo-labels -> G2P/P2G -> JSA), compared against P1 L-G2P and P1 L-vow at 77.7 h; arms 2-3 = JSA with lexicon weak labels.
- Found while revising: hand labels with short vowels break the CTC length rule of a character-input G2P for about 64% of utterances (as L-vow does), and the code silently masks them, so arm 1 also needs the input repetition (k = 2). 100 utterances are about 6 minutes here (paper: about 10).
- No JSA training (user). Neither gold list has been drawn yet; the paper's copy is on Drive `for_mohammad/plan_jsa_persian.md`.

### Drive cleanup 2 (user-approved, 2026-12-09 06:10 UTC)
- Same rules and script (`scripts/lease/drive_cleanup_plan.py`; list with sizes and MD5s: `~/joblogs/drive_cleanup_20261209/plan.tsv`, also on Drive `logs/lease/`). Moved to the Drive **trash** (recoverable for 30 days): 14 files, **15,162,381,502 B (15.16 GB)**:
  `fa_S2_full_bpe500_s1/check/checkpoint.{006e3050s,007e3660s,008e4270s,017e9760s,018e10370s,019e10980s,020e11590s,021e12200s,022e12810s,025e14640s,026e15250s,027e15860s,029e17080s}.pt` and `fa_P1-lg2p_1h_s2/check/checkpoint.198e1384s.pt`.
- Kept: best-3 + latest (S2 full: `041e24400s`, `044e26230s`, `065e39040s`; L-G2P 1h s2: `052e360s`, `063e440s`, `066e456s`, `319e2232s`), `best-3.pt`, `checkpoint.pt`, `checkpoint.list`. Both runs' manifests re-checked on Drive afterwards: 19/19 and 20/20 files match size and MD5.
- Drive trash 116.7 -> 130.8 GiB; "used" does not drop until the trash is emptied.

## END OF LEASE (2026-12-09; the machine's disk is wiped 2026-12-10 00:46 UTC). Read this first.

**Finished** (all on Drive, MD5-verified; code on GitHub branch `lease-seeds`):
- Round-2 systems scored (`results/round2/results_r2.csv`, 156 rows, 26 runs); bootstrap CIs; `REPORT.md` / `REPORT.pdf` (final, 2026-12-08 results, one page; 91 table checks, 0 mismatches; pytest 59 passed). Drive: `results/`, `results/round2/`, `for_mohammad/` (`REPORT.pdf`, `plan_jsa_persian.md`).
- Seed variation: 1 h and 10 h: S2, P1 L-vow, P1 L-G2P with 3 seeds each; 77.7 h: S2 and P1 L-vow with 2 seeds (**final: no seed 2**, user 2026-12-09; wording "S2 slightly better, 2 seeds"). Table: `results/round2/seed_summary.md`.
- Checkpoints (best-3 + latest + `best-3.pt`), log-probs (`decode/<set>/ark.tar`), scoring outputs (`scoring_r2_*.tar`, `decode/scores_r2.json`) of every run: Drive `exp/<run>/`. Job logs: Drive `logs/lease/`.
- Drive cleanups 1 and 2 (trash only).

**Pending (needs the user; no GPU needed):**
- D. Hand-check: the user fills `corrected` in `handcheck_100.csv`, then `python3 scripts/round2/score_handcheck.py handcheck_100.csv` on any machine (section D above). Result goes into the report afterwards (`report_r2.py` has no hand-check section yet).
- E. JSA: plan revised (gold set from the training pool only); under review with Prof. Ou. **No JSA training** until approved. Next concrete step after approval: draw gold lists (R) and/or (F) from `train_full` (CPU, minutes) and make the labelling sheet.
- Not done and not planned: seed 2 at 77.7 h; more seeds for L-G2P 77.7 h and P0.

**Nothing is running.** No run is half-trained, so nothing needs to be resumed on Colab. The "RESUME ON COLAB" section above stays valid as a recipe for new GPU runs (branch `lease-seeds`).

**How to continue on a new machine:**
1. `git clone` the repo, `git checkout lease-seeds`.
2. Light work (report, hand-check, merge): Python 3.10+ is enough for `score_handcheck.py`; for the report tool chain see `scripts/lease/setup_py.sh` (venv) and `scripts/lease/pdf_deps.sh` (PDF). Rebuild everything: `bash scripts/lease/finalize.sh` (needs `~/persian_asr_data/exp/*/decode/scores_r2.json`, restorable with `rclone copy gdrive:persian_asr/exp ~/persian_asr_data/exp --include "*/decode/scores_r2*.json"`).
3. GPU work: a Colab runtime through `scripts/colab/gpu_run.sh` (as in "RESUME ON COLAB"), or a server: `scripts/lease/setup_py.sh`, `build_kaldi_min.sh`, `scripts/lease/restore.sh` (Drive -> local with MD5 check; then `fix_scp.sh` for the feature paths), as in section A.
