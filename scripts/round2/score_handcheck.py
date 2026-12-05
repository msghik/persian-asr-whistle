#!/usr/bin/env python3
"""Step 5: score the user's hand corrections of handcheck_100.csv -> label error rate of each lexicon by type.

  python scripts/round2/score_handcheck.py handcheck_100.csv [--out results/round2/handcheck_scores]

Conventions (user, 2026-12-05; also in PROGRESS.md):
- `corrected` = what the speaker actually said in the audio (not a dictionary pronunciation), written in L-vow's
  phone set (29 phones; tie-bar t͡ʃ d͡ʒ; pʰ), one " | " segment per transcript word.
- L-G2P is mapped onto that set before comparing: affricates written as two phones (t ʃ, d ʒ) are merged into one,
  and the tie bar is notation only (t͡ʃ = tʃ); these spelling-only differences are never errors
  (persian_asr.label_errors.merge_affricates). A "p" typed in `corrected` is read as pʰ, an ASCII "g" as ɡ.
- Ezafe: the user appends e to the word that carries it, inside that word's segment. A corrected word has an ezafe
  when it ends in one e more than its L-vow pronunciation (rules in split_ezafe). The ezafe is taken off
  the word, scored as category `ezafe` (the lexicons never contain ezafe), and the rest of the word is scored normally.
- A word prefixed with "?" is uncertain: excluded from every rate (in both lexicons) and counted.
- An utterance whose corrected segment count differs from its word count is not scored (listed); an empty
  `corrected` cell means the utterance was not checked (counted).
Label error rate (per lexicon) = errors / reference phones x 100, reference = the corrected phones (ezafe included);
errors by type: missing short vowels æ/e/o (each, and together), j vs i, o vs u/v, ezafe, other (sub + del + ins).
Alignment and typing: persian_asr.label_errors (Levenshtein per word).
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from persian_asr import label_errors as le  # noqa: E402

LVOW_29 = {"b", "d", "d͡ʒ", "e", "f", "h", "i", "j", "k", "l", "m", "n", "o", "pʰ", "r", "s", "t", "t͡ʃ", "u", "v",
           "x", "z", "æ", "ɒ", "ɡ", "ɣ", "ʃ", "ʒ", "ʔ"}
VOWELS = {"æ", "e", "o", "ɒ", "i", "u"}
TYPED = {"p": "pʰ", "g": "ɡ", "tʃ": "t͡ʃ", "dʒ": "d͡ʒ"}
TYPES = ["missing_short_vowel", "missing_æ", "missing_e", "missing_o", "j_vs_i", "o_vs_u_v", "ezafe", "other"]


def split_ezafe(corr: list[str], lvow: list[str]) -> tuple[list[str], bool]:
    """(word without its ezafe, has_ezafe). The ezafe is the e the user appended beyond the L-vow pronunciation:
    - L-vow ends in a consonant (or is empty): corrected ends in e;
    - L-vow ends in a vowel: corrected ends in "j e" (and L-vow does not), or in e after a vowel other than e,
      or in "e e" when L-vow ends in e.
    A word-final e that L-vow wrongly lacks is read as an ezafe (inherent ambiguity of the convention)."""
    if not corr:
        return corr, False
    if lvow and lvow[-1] in VOWELS:
        if corr[-2:] == ["j", "e"] and lvow[-2:] != ["j", "e"]:
            return corr[:-2], True
        if corr[-1] == "e" and (lvow[-1] != "e" or corr[-2:] == ["e", "e"]):
            return corr[:-1], True
        return corr, False
    if corr[-1] == "e":
        return corr[:-1], True
    return corr, False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "results/round2/handcheck_scores")
    a = ap.parse_args()
    rows = list(csv.DictReader(a.csv.open(encoding="utf-8-sig")))
    tot = {lex: collections.Counter() for lex in ("lg2p", "lvow")}
    info = collections.Counter()
    unknown = collections.Counter()
    bad_utts, per_word = [], []
    for r in rows:
        if not (r.get("corrected") or "").strip():
            info["utts_not_checked"] += 1
            continue
        segs = {k: [s.strip() for s in r[k].split("|")] for k in ("lg2p", "lvow", "corrected")}
        n = len(r["transcript"].split())
        if any(len(v) != n for v in segs.values()):
            bad_utts.append({"id": r["id"], "words": n, **{k: len(v) for k, v in segs.items()}})
            continue
        info["utts_scored"] += 1
        for i, w in enumerate(r["transcript"].split()):
            c = segs["corrected"][i]
            if c.startswith("?"):
                info["words_uncertain_excluded"] += 1
                continue
            info["words_scored"] += 1
            corr = [TYPED.get(p, p) for p in c.split()]
            unknown.update(p for p in corr if p not in LVOW_29)
            lvow = segs["lvow"][i].split()
            core, ez = split_ezafe(corr, lvow)
            info["ezafe_in_corrected"] += ez
            ref = " ".join(core + (["+e"] if ez else []))
            for lex in ("lg2p", "lvow"):
                c_ = le.classify(ref, segs[lex][i])
                c_["other"] = c_.pop("other_sub") + c_.pop("other_del") + c_.pop("other_ins")
                tot[lex].update(c_)
                if any(c_[t] for t in TYPES):
                    per_word.append({"id": r["id"], "word": w, "lexicon": lex, "corrected": c, "label": segs[lex][i],
                                     **{t: c_[t] for t in TYPES if c_[t]}})
    res = {"conventions": __doc__.split("Conventions")[1].split("Label error rate")[0].strip(),
           "counts": dict(info), "unscorable_utts": bad_utts, "symbols_outside_lvow_set": dict(unknown), "lexicons": {}}
    for lex, c in tot.items():
        n_ref = c["ref_phones"]
        errs = sum(c[t] for t in TYPES if t not in ("missing_æ", "missing_e", "missing_o"))
        res["lexicons"][lex] = {"ref_phones": n_ref, "errors": errs,
                                "label_error_rate": round(100 * errs / max(1, n_ref), 2),
                                "by_type_count": {t: c[t] for t in TYPES},
                                "by_type_rate": {t: round(100 * c[t] / max(1, n_ref), 2) for t in TYPES}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    with a.out.with_name(a.out.name + "_errors.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["id", "word", "lexicon", "corrected", "label"] + TYPES)
        wr.writeheader()
        wr.writerows(per_word)
    md = ["# Hand-check: label error rate by lexicon", "", f"Counts: {json.dumps(dict(info))}", "",
          "| type | " + " | ".join(f"{l} count | {l} % of ref phones" for l in tot) + " |", "|---|" + "---|---|" * len(tot)]
    for t in TYPES:
        md.append(f"| {t} | " + " | ".join(f"{res['lexicons'][l]['by_type_count'][t]} | {res['lexicons'][l]['by_type_rate'][t]}"
                                           for l in tot) + " |")
    md.append("| **all** | " + " | ".join(f"{res['lexicons'][l]['errors']} | **{res['lexicons'][l]['label_error_rate']}**"
                                         for l in tot) + " |")
    md += ["", "missing_æ/e/o are included in missing_short_vowel (not added twice).",
           f"Symbols outside the L-vow set in `corrected`: {dict(unknown) or 'none'}; unscorable utterances: {len(bad_utts)}."]
    a.out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
