#!/usr/bin/env python3
"""Seed variation (C): mean +- std over seeds 0,1,2 and the per-seed ordering checks -> results/round2/seed_summary.{json,md}.

  python scripts/round2/seed_summary.py [--results results/round2/results_r2.csv]

Seed 0 = the round-2 run (Colab L4/A100); seeds 1, 2 = this lease (RTX 6000), identical configs, only --seed changes
(and, from CAT patch 3, the batch order). std = sample standard deviation (n - 1) over the seeds that exist; a system
with fewer than 3 seeds is reported with n and without std. All values are read from results_r2.csv (test, LM decode at
the dev-tuned weight; greedy PER; segmentation-free CER); nothing is typed by hand.
Ordering checks, per seed s: S2 - P1 L-vow > 0 (P1 L-vow better) and P1 L-G2P - P1 L-vow > 0, on test LM WER.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SYSTEMS = {  # key -> (label, run id template with {s} = seed, {h} = size)
    "S2": ("S2 rerun (BPE500, Whistle init)", "fa_S2r_{h}_bpe500_id_s{s}"),
    "P1-lvow": ("P1 L-vow", "fa_P1-lvow_{h}_s{s}"),
    "P1-lg2p": ("P1 L-G2P", "fa_P1-lg2p_{h}_s{s}"),
}
SEEDS = (0, 1, 2)
CELLS = [("S2", "10h"), ("P1-lvow", "10h"), ("P1-lg2p", "10h"), ("S2", "1h"), ("P1-lvow", "1h")]  # = the 10 extra runs + seed 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results/round2/results_r2.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results/round2/seed_summary")
    a = ap.parse_args()
    rows = {(r["run_id"], r["set"], r["decoding"].split()[0]): r for r in csv.DictReader(a.results.open(encoding="utf-8"))}

    def get(run: str, s: str, dec: str, col: str):
        r = rows.get((run, s, dec))
        return float(r[col]) if r and r[col] not in ("", None) else None

    out: dict = {"cells": {}, "orderings": []}
    for sysk, size in CELLS:
        label, tmpl = SYSTEMS[sysk]
        per_seed = {}
        for sd in SEEDS:
            run = tmpl.format(h=size, s=sd)
            if (run, "test", "lm") not in rows:
                continue
            per_seed[sd] = {"run": run, "test_wer": get(run, "test", "lm", "wer"), "dev_wer": get(run, "dev", "lm", "wer"),
                            "lm_weight": get(run, "test", "lm", "lm_weight"), "cer_segfree": get(run, "test", "lm", "cer_segfree"),
                            "per": get(run, "test", "greedy", "per"), "best_step": rows[(run, "test", "lm")]["best_step"],
                            "final_step": rows[(run, "test", "lm")]["final_step"]}
        cell = {"label": label, "size": size, "per_seed": per_seed, "n": len(per_seed)}
        for k in ("test_wer", "dev_wer", "cer_segfree", "per"):
            v = [p[k] for p in per_seed.values() if p[k] is not None]
            if v:
                cell[k] = {"mean": round(st.fmean(v), 2), "std": round(st.stdev(v), 2) if len(v) > 1 else None,
                           "min": min(v), "max": max(v)}
        out["cells"][f"{sysk}_{size}"] = cell

    def order(name: str, a_key: str, b_key: str, size: str) -> None:
        A, B = out["cells"][f"{a_key}_{size}"]["per_seed"], out["cells"][f"{b_key}_{size}"]["per_seed"]
        seeds = sorted(set(A) & set(B))
        diffs = {s: round(A[s]["test_wer"] - B[s]["test_wer"], 2) for s in seeds}
        out["orderings"].append({"name": name, "size": size, "A": a_key, "B": b_key, "seeds": seeds, "diff_A_minus_B": diffs,
                                 "holds_every_seed": bool(seeds) and all(d > 0 for d in diffs.values()),
                                 "all_three_seeds": seeds == list(SEEDS),
                                 "worst_B_vs_best_A": (round(min(x["test_wer"] for x in A.values())
                                                             - max(x["test_wer"] for x in B.values()), 2) if A and B else None)})

    order("S2 worse than P1 L-vow (S2 - P1 L-vow > 0)", "S2", "P1-lvow", "10h")
    order("S2 worse than P1 L-vow (S2 - P1 L-vow > 0)", "S2", "P1-lvow", "1h")
    order("P1 L-G2P worse than P1 L-vow (L-G2P - L-vow > 0)", "P1-lg2p", "P1-lvow", "10h")
    a.out.with_suffix(".json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    f = lambda m: "–" if m is None else (f"{m['mean']:.2f} ± {m['std']:.2f}" if m["std"] is not None else f"{m['mean']:.2f}")
    md = ["# Seed variation (test LM WER, dev-tuned LM weight)", "",
          "mean ± sample std (n-1) over seeds 0, 1, 2; seed 0 = round-2 run (Colab L4/A100), seeds 1-2 = RTX 6000, same config.", "",
          "| system | size | n seeds | test WER mean ± std | min–max | seed 0 / 1 / 2 | dev WER | seg-free CER | greedy PER | LM weights |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for c in out["cells"].values():
        if not c["n"]:
            continue
        ps = c["per_seed"]
        md.append(f"| {c['label']} | {c['size']} | {c['n']} | **{f(c['test_wer'])}** | {c['test_wer']['min']:.2f}–{c['test_wer']['max']:.2f} | "
                  + " / ".join(f"{ps[s]['test_wer']:.2f}" if s in ps else "–" for s in SEEDS) + f" | {f(c['dev_wer'])} | "
                  f"{f(c.get('cer_segfree'))} | {f(c.get('per'))} | " + " / ".join(f"{ps[s]['lm_weight']:g}" if s in ps else "–" for s in SEEDS) + " |")
    md += ["", "## Orderings per seed (test LM WER differences A − B)", "",
           "| comparison | size | A − B for seed 0 / 1 / 2 | holds for every seed | seeds present |", "|---|---|---|---|---|"]
    for o in out["orderings"]:
        md.append(f"| {o['name']} | {o['size']} | " + " / ".join(f"{o['diff_A_minus_B'][s]:+.2f}" if s in o["diff_A_minus_B"] else "–" for s in SEEDS)
                  + f" | {('yes' if o['all_three_seeds'] else 'yes so far') if o['holds_every_seed'] else 'NO'} | {len(o['seeds'])} of 3 |")
    a.out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
