#!/usr/bin/env python3
"""Step 0 (round 2): verify the Drive restore against PROGRESS.md / results.csv.

  python scripts/round2/verify_restore.py [--data ~/persian_asr_data]

Checks (exit 1 if any fails):
- utterance counts of every prepared set equal the round-1 data card (PROGRESS.md);
- LM fa_clean: 78,005 text lines, 21,052-word vocabulary (word_list);
- every round-1 run has best-3.pt, run_info.json and greedy + dev-tuned LM hypotheses for dev and test;
- WER/CER recomputed from the restored hypotheses with the round-1 scorer equal results/results.csv (2 dp).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from persian_asr import decoding  # noqa: E402

EXPECTED_SETS = {"train_10m": 169, "train_1h": 1005, "train_10h": 10080, "train_full": 78005,
                 "dev": 10755, "test": 10755}
FA_RUNS = ["fa_S1_1h_bpe500_s0", "fa_S2_1h_bpe500_s0", "fa_S1_10h_bpe500_s0", "fa_S2_10h_bpe500_s0",
           "fa_S1_full_bpe500_s0", "fa_S2_full_bpe500_s0", "fa_S1mono_1h_bpe500_s0", "fa_S1mono_10h_bpe500_s0"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("PERSIAN_ASR_DATA", str(Path.home() / "persian_asr_data")))
    data = Path(ap.parse_args().data)
    fails = []

    def check(ok: bool, msg: str) -> None:
        print(("OK   " if ok else "FAIL ") + msg)
        if not ok:
            fails.append(msg)

    for s, n in EXPECTED_SETS.items():
        f = data / "prep/fa" / s / "text"
        got = len(decoding.read_text(f)) if f.exists() else -1
        check(got == n, f"prep/fa/{s}/text: {got} utts (expected {n})")
    lm = data / "lm/fa_clean"
    lm_text = decoding.read_text(lm / "lm_train.text")   # "lm0000000<TAB>text" lines
    nl = len(lm_text)
    check(nl == 78005, f"lm/fa_clean/lm_train.text: {nl} lines (expected 78005)")
    words = [l.split()[0] for l in (lm / "word_list").read_text(encoding="utf-8").splitlines() if l.strip()]
    check(len(words) == 21052, f"lm/fa_clean/word_list: {len(words)} entries (expected 21052)")
    vocab_text = {w for t in lm_text.values() for w in t.split()}
    check(len(vocab_text) == 21052, f"distinct words in lm_train.text: {len(vocab_text)} (expected 21052)")
    check(set(words) == vocab_text, "word_list == set of LM-text words")

    rows = {r["run_id"]: r for r in csv.DictReader((ROOT / "results/results.csv").open()) if r["lang"] == "fa"}
    for run in FA_RUNS:
        e = data / "exp" / run
        check((e / "check/best-3.pt").is_file() and (e / "run_info.json").is_file(), f"{run}: best-3.pt + run_info.json")
        r = rows[run]
        for s in ("dev", "test"):
            ref = decoding.read_text(data / "prep/fa" / s / "text")
            for kind, fname in (("greedy", "greedy.hyp"), ("lm", "fst_fa_clean_best.hyp")):
                f = e / "decode" / s / fname
                if not f.is_file():
                    check(False, f"{run} {s} {fname} missing")
                    continue
                hyp = decoding.read_text(f)
                w, c = decoding.score(ref, hyp)["er"], decoding.score(ref, hyp, cer=True)["er"]
                ew, ec = float(r[f"{s}_wer_{kind}"]), float(r[f"{s}_cer_{kind}"])
                check(round(w, 2) == ew and round(c, 2) == ec and len(hyp) == len(ref),
                      f"{run} {s} {kind}: recomputed WER/CER {w:.2f}/{c:.2f} vs results.csv {ew}/{ec}; {len(hyp)} hyps")
    print(f"\n{len(fails)} failed checks")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
