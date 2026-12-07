# L-vow: the vowelized lexicon (round 2)

Sources: `results/round2/lexicons_report.json`, `results/round2/phone_inventory_r2.md`, `scripts/round2/build_lexicons.py`, PROGRESS.md (Step 3, D5).

**What it is.** A pronunciation lexicon that writes Persian words with their vowels, including the short vowels that Persian script usually leaves unwritten. It is the second lexicon of round 2, next to L-G2P (the lexicon from the provided G2P pipeline). Both cover the same 21,000-word decoding vocabulary and 29,687 words in all (vocabulary plus dev/test word types).

**How it was built** (decision D5, 2026-12-04):
- **KaamelDict** (Hugging Face MahtaFetrat/KaamelDict, 116,609 headwords) for every word it contains: 12,608 vocabulary words directly, plus 934 found through their form without ZWNJ (zero-width non-joiner).
  - Where KaamelDict gives several pronunciations, the most probable one is used. For 212 words the probabilities tie, and 907 words have several pronunciations without probabilities; the first listed is taken in both cases.
  - 20 rows without a pronunciation and 4 pronunciations containing a space were skipped.
- **persian-byt5-g2p**, a G2P model trained on KaamelDict with the same symbols, for the remaining 7,458 vocabulary words. 12,430 words went through it, all with a usable output.
- One fixed symbol map turns KaamelDict/ByT5 symbols into the round-2 phone spelling (A→ɒ, a→æ, y→j, j→d͡ʒ, C→t͡ʃ, S→ʃ, Z→ʒ, q→ɣ, ?→ʔ, g→ɡ, p→pʰ; the rest unchanged).
  - The affricates use Whistle's tie-bar units (t͡ʃ, d͡ʒ).
  - pʰ is the only phone Whistle-small lacks. Its P1 output row was initialised from Whistle's p.
- **Licence.** KaamelDict and persian-byt5-g2p are GPL. The dictionary and the derived lexicon stay on Drive and are never committed to git.
- **Why these sources.** No candidate was both permissively licensed and well covering. KaamelDict covers 64.3% of the vocabulary types and 91.5% of LM tokens; WikiPron covers 28% / 74%; the Tihu-based PersianG2P data covers 17% / 69%.

**Phone set: 29 phones.** b d d͡ʒ e f h i j k l m n o pʰ r s t t͡ʃ u v x z æ ɒ ɡ ɣ ʃ ʒ ʔ.

**How it differs from L-G2P (23 phones).** L-vow has 6 phones that L-G2P lacks:

| phone | in L-vow | share of L-vow training phone tokens (full set) |
|---|---|---|
| æ | the short vowel "a", usually unwritten | 11.27% |
| i | long i | 5.99% |
| u | long u | 2.13% |
| v | the consonant v | 1.19% |
| t͡ʃ | the affricate "ch", one unit | 0.54% |
| d͡ʒ | the affricate "j", one unit | 0.81% |

- **What L-G2P does instead.** It has no æ, writes the letter ی as j where L-vow has i, and writes و as o where L-vow has u or v. It spells the affricates as two phones (t ʃ, d ʒ).
- **How many tokens are affected.** 21.9% of L-vow's phone tokens (full training set) use one of these six phones.
- **Against Prof. Ou's 27-phone set (section 4):** L-vow lacks only a, and adds d͡ʒ, t͡ʃ and v; L-G2P lacks a, i, u and æ.

**Shared conventions.**
- 75 Latin-script words have no pronunciation in either lexicon. The 52 of them in the LM vocabulary were dropped from both lexicons and from the LM (D4), so the decoding vocabulary is 21,000 words.
- The same LM and the same graph recipe are used for both lexicons. TLG sizes: L-vow 123.9 MB, L-G2P 105.7 MB.

**Accuracy check.** Pending: handcheck_100.csv (100 test utterances, both lexicons' labels side by side) is waiting for the hand corrections. Its scoring reports each lexicon's label error rate by type (missing short vowels, j vs i, o vs u/v, ezafe, other).
