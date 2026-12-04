#!/usr/bin/env python3
"""Step 1 (round 2): re-score the round-1 subword runs (S1, S2, S1mono) with the D9 metrics.

  python scripts/round2/rescore_d9.py [--data ~/persian_asr_data]  -> results/round2/d9_subword.csv

Uses the restored hypotheses only (no retraining, no re-decoding): decode/<set>/greedy.hyp and the dev-tuned
LM hypotheses decode/<set>/fst_fa_clean_best.hyp (LM weight from run_info/results.csv, tuned on dev WER as written
in round 1). References: prep/fa/<set>/text (round-1 normalized text).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from persian_asr import decoding, metrics_r2  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("PERSIAN_ASR_DATA", str(Path.home() / "persian_asr_data")))
    data = Path(ap.parse_args().data)
    r1 = {r["run_id"]: r for r in csv.DictReader((ROOT / "results/results.csv").open()) if r["lang"] == "fa"}
    out_rows = []
    for run, r in r1.items():
        info = json.loads((data / "exp" / run / "run_info.json").read_text())
        for s in ("dev", "test"):
            ref = decoding.read_text(data / "prep/fa" / s / "text")
            for kind, fname in (("greedy", "greedy.hyp"), ("lm", "fst_fa_clean_best.hyp")):
                hyp = decoding.read_text(data / "exp" / run / "decode" / s / fname)
                m = metrics_r2.d9_text(ref, hyp)
                out_rows.append({"run_id": run, "system": r["system"], "units": r["units"], "hours": r["hours"],
                                 "tokenizer": Path(info["tokenizer"]).name, "set": s, "decoding": kind,
                                 "lm_weight": r["lm_weight"] if kind == "lm" else "", **m})
    out = ROOT / "results/round2/d9_subword.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    for row in out_rows:
        print("\t".join(str(v) for v in row.values()))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
