#!/usr/bin/env python3
"""Step 5: hand-check sheet for the two lexicons (Colab CPU).

  python scripts/round2/make_handcheck.py  -> DATA/handcheck/handcheck_100.csv (+ Drive handcheck/), README

100 random test utterances (seed 20261205, sorted ids sampled with random.Random(seed).sample), columns:
  id, audio_file, transcript, lg2p, lvow, corrected
audio_file: the clip on Drive, persian_asr/handcheck_audio/<id>.mp3 (scripts/colab/handcheck_audio.sh).
lg2p / lvow: the reference phone labels used for PER (lexicon_all.txt, as step3_graphs.py builds labels/test.phn),
written word by word with " | " between words so a correction can be made per word; a word without a pronunciation
is shown as <no-pron> (it is left out of labels/test.phn). corrected: empty, for the user (same " | " format).
The phone strings joined without the " | " are checked to equal labels/test.phn for every utterance.
Encoding UTF-8 with BOM (opens correctly in Excel / Google Sheets).
"""
from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from persian_asr import catrun, decoding  # noqa: E402

SEED = 20261205
N = 100


def main() -> None:
    D = catrun.DATA
    text = decoding.read_text(D / "prep/fa/test/text")
    ids = random.Random(SEED).sample(sorted(text), N)
    lex, lab = {}, {}
    for name in ("lg2p", "lvow"):
        lex[name] = dict(l.split("\t", 1) for l in (D / "lexicon" / name / "lexicon_all.txt").read_text(encoding="utf-8").splitlines() if l.strip())
        lab[name] = decoding.read_text(D / "lexicon" / name / "labels" / "test.phn")
    out = D / "handcheck" / "handcheck_100.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    stats = {"seed": SEED, "n": N, "words": 0, "no_pron": {"lg2p": 0, "lvow": 0}}
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "audio_file", "transcript", "lg2p", "lvow", "corrected"])
        for u in sorted(ids):
            words = text[u].split()
            stats["words"] += len(words)
            row = [u, f"handcheck_audio/{u}.mp3", text[u]]
            for name in ("lg2p", "lvow"):
                prons = [lex[name].get(x, "<no-pron>").strip() for x in words]
                stats["no_pron"][name] += prons.count("<no-pron>")
                flat = " ".join(p for p in prons if p != "<no-pron>")
                assert flat.split() == lab[name][u].split(), (u, name)
                row.append(" | ".join(prons))
            w.writerow(row + [""])
    (out.parent / "README.txt").write_text(__doc__ + "\n" + json.dumps(stats, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False), out)


if __name__ == "__main__":
    main()
