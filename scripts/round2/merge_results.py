#!/usr/bin/env python3
"""Merge the per-job scoring CSVs into results/round2/results_r2.csv (VPS, no data needed).

  python scripts/round2/merge_results.py --scores DIR CSV_OLDEST ... CSV_NEWEST [--out results/round2/results_r2.csv]

Each scoring job (scripts/colab/score_job.sh) writes its own results_r2_<job>.csv; a later job re-scoring a run
(e.g. the LM stage on the widened 0.1-1.5 grid) supersedes the earlier rows. Rows are keyed by
(run_id, set, decoding); the CSVs are given oldest first and the newest row for a key wins.
Checks (assert): every LM row matches its run's decode/scores_r2.json (DIR/<run_id>/scores_r2.json, from Drive):
the grid is FINAL_GRID, lm_weight is the JSON's best weight, the best is not at a grid edge, and the dev/test WER
equal the JSON's; every run has greedy, nolm and lm rows for dev and test.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FINAL_GRID = "0.1:1.5:0.1"


def kind(decoding: str) -> str:
    return decoding.split()[0]  # "nolm (flat0 graph = LM weight 0)" -> "nolm"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csvs", nargs="+", type=Path)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "results/round2/results_r2.csv")
    a = ap.parse_args()
    merged: dict[tuple, dict] = {}
    fields: list[str] = []
    for f in a.csvs:
        with f.open(encoding="utf-8") as fh:
            rd = csv.DictReader(fh)
            # newest header first; "source" is written once, at the end (the merged file is itself an input: re-adding it
            # created one more "source" column per merge until 2026-12-09)
            fields = [x for x in rd.fieldnames if x != "source"] + [x for x in fields if x not in rd.fieldnames]
            for r in rd:
                merged[(r["run_id"], r["set"], kind(r["decoding"]))] = r | {"source": r.get("source") or f.name}
    runs = sorted({k[0] for k in merged})
    for run in runs:
        for s in ("dev", "test"):
            for d in ("greedy", "nolm", "lm"):
                assert (run, s, d) in merged, f"missing {run} {s} {d}"
        lm = json.loads((a.scores / run / "scores_r2.json").read_text())["lm"]
        assert lm["grid"] == FINAL_GRID, (run, lm["grid"])
        assert not lm["best_at_grid_edge"], run
        for s in ("dev", "test"):
            r = merged[(run, s, "lm")]
            assert float(r["lm_weight"]) == lm["lm_weight"], (run, s, r["lm_weight"], lm["lm_weight"])
            assert abs(float(r["wer"]) - lm[s]["wer"]) < 1e-9, (run, s, r["wer"], lm[s]["wer"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields + ["source"])
        w.writeheader()
        for k in sorted(merged):
            w.writerow(merged[k])
    print(f"{len(merged)} rows, {len(runs)} runs -> {a.out}; all LM rows on grid {FINAL_GRID}, none at an edge")


if __name__ == "__main__":
    main()
