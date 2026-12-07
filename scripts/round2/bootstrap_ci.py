#!/usr/bin/env python3
"""Bootstrap 95% confidence intervals on the test set (Colab CPU; needs the runs' decode outputs).

  python scripts/round2/bootstrap_ci.py [--reps 1000] [--out results/round2/bootstrap_ci]

Per system (every run in results/round2/results_r2.csv): test WER of the LM decode (lm_r2_best.hyp, the dev-tuned
weight) and, for phone systems, test PER of the greedy phone output (greedy_r2.hyp vs labels/<lex>/test.phn).
Per pair (PAIRS): the paired difference A - B on the same resampled utterances.
Method: utterances resampled with replacement (n = all 10,755 test utterances, `--reps` replicates, seed 20261207);
a replicate's WER = sum of word errors / sum of reference words over the drawn utterances (corpus-level, as the point
estimate); 95% CI = 2.5th and 97.5th percentiles. Per-utterance errors come from the same text preparation and jiwer
alignment as persian_asr.decoding.score, and the point estimate of every system is asserted equal to results_r2.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from persian_asr import catrun, decoding  # noqa: E402

SEED = 20261207
PAIRS = [  # (A, B): CI of A - B
    ("fa_S2r_10h_bpe500_id_s0", "fa_P1-lvow_10h_s0"), ("fa_S2r_10h_bpe500_id_s0", "fa_P1-lg2p_10h_s0"),
    ("fa_P1-lg2p_10h_s0", "fa_P1-lvow_10h_s0"),
    ("fa_S2r_1h_bpe500_id_s0", "fa_P1-lvow_1h_s0"), ("fa_S2r_1h_bpe500_id_s0", "fa_P1-lg2p_1h_s0"),
    ("fa_P1-lg2p_1h_s0", "fa_P1-lvow_1h_s0"),
    ("fa_S2_full_bpe500_s0", "fa_P1-lvow_full_s0"), ("fa_S2_full_bpe500_s0", "fa_P1-lg2p_full_s0"),
    ("fa_P1-lg2p_full_s0", "fa_P1-lvow_full_s0"),
    ("fa_P0-lg2p_10h_s0", "fa_P0-lvow_10h_s0"), ("fa_P0-lvow_10h_s0", "fa_P1-lvow_10h_s0"),
    ("fa_P0-lg2p_10h_s0", "fa_P1-lg2p_10h_s0"),
    ("fa_P0-lg2p_full_s0", "fa_P1-lg2p_full_s0"),
]


def utt_errors(ids: list[str], refs: dict[str, str], hyps: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """(errors, reference words) per utterance of `ids`, exactly as decoding.score(refs, hyps) counts them; an id
    without a reference (e.g. a test utterance left out of labels/test.phn) counts 0 and 0, as score skips it."""
    import jiwer
    err, n = np.zeros(len(ids)), np.zeros(len(ids))
    for i, u in enumerate(ids):
        if u not in refs:
            continue
        g, h = decoding._prep(refs[u], False), decoding._prep(hyps.get(u, ""), False)
        if not g:
            err[i] = len(h.split())
            continue
        o = jiwer.process_words(g, h)
        err[i], n[i] = o.substitutions + o.deletions + o.insertions, o.hits + o.substitutions + o.deletions
    return err, n


def ci(x: np.ndarray) -> list[float]:
    return [round(float(np.percentile(x, 2.5)), 2), round(float(np.percentile(x, 97.5)), 2)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--results", type=Path, default=ROOT / "results/round2/results_r2.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results/round2/bootstrap_ci")
    a = ap.parse_args()
    rows = list(csv.DictReader(a.results.open(encoding="utf-8")))
    want = {(r["run_id"], r["decoding"].split()[0]): r for r in rows if r["set"] == "test"}
    runs = sorted({r["run_id"] for r in rows})
    refs = decoding.read_text(catrun.DATA / "prep/fa/test/text")
    ids0 = sorted(refs)
    idx = np.random.default_rng(SEED).integers(0, len(ids0), size=(a.reps, len(ids0)))  # same draws for every system
    stats: dict[str, dict] = {}
    for run in runs:
        dec = catrun.DATA / "exp" / run / "decode" / "test"
        e, n = utt_errors(ids0, refs, decoding.read_text(dec / "lm_r2_best.hyp"))
        point = round(100 * e.sum() / n.sum(), 2)
        assert point == float(want[(run, "lm")]["wer"]), (run, point, want[(run, "lm")]["wer"])
        stats[run] = {"lm_wer": {"point": point, "e": e, "n": n}}
        lex = want[(run, "lm")]["lexicon"]
        if want[(run, "greedy")]["per"]:
            pref = decoding.read_text(catrun.DATA / "lexicon" / lex / "labels" / "test.phn")
            pe, pn = utt_errors(ids0, pref, decoding.read_text(dec / "greedy_r2.hyp"))
            point = round(100 * pe.sum() / pn.sum(), 2)
            assert point == float(want[(run, "greedy")]["per"]), (run, "per", point, want[(run, "greedy")]["per"])
            stats[run]["greedy_per"] = {"point": point, "e": pe, "n": pn}
        print(run, {k: v["point"] for k, v in stats[run].items()}, flush=True)
    out = {"method": __doc__.split("Method: ")[1].strip(), "reps": a.reps, "seed": SEED, "systems": {}, "pairs": []}
    for run, m in stats.items():
        out["systems"][run] = {}
        for k, v in m.items():
            bs = 100 * v["e"][idx].sum(1) / v["n"][idx].sum(1)
            out["systems"][run][k] = {"point": v["point"], "ci95": ci(bs)}
    for x, y in PAIRS:
        if x not in stats or y not in stats:
            out["pairs"].append({"a": x, "b": y, "missing": True})
            continue
        A, B = stats[x]["lm_wer"], stats[y]["lm_wer"]
        d = 100 * A["e"][idx].sum(1) / A["n"][idx].sum(1) - 100 * B["e"][idx].sum(1) / B["n"][idx].sum(1)
        out["pairs"].append({"a": x, "b": y, "metric": "test LM WER", "diff": round(A["point"] - B["point"], 2),
                             "ci95": ci(d), "p_a_not_worse": round(float((d <= 0).mean()), 4)})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(out, indent=1))
    md = ["# Bootstrap 95% CIs (test)", "", out["method"], "",
          "| system | LM WER | 95% CI | greedy PER | 95% CI |", "|---|---|---|---|---|"]
    for run, m in out["systems"].items():
        p = m.get("greedy_per")
        md.append(f"| {run} | {m['lm_wer']['point']} | {m['lm_wer']['ci95'][0]}–{m['lm_wer']['ci95'][1]} | "
                  + (f"{p['point']} | {p['ci95'][0]}–{p['ci95'][1]} |" if p else "– | – |"))
    md += ["", "| A | B | WER A − B | 95% CI | share of replicates with A ≤ B |", "|---|---|---|---|---|"]
    for p in out["pairs"]:
        md.append(f"| {p['a']} | {p['b']} | " + ("not scored | | |" if p.get("missing") else
                  f"{p['diff']} | {p['ci95'][0]} to {p['ci95'][1]} | {p['p_a_not_worse']} |"))
    a.out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
