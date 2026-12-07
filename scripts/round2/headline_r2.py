#!/usr/bin/env python3
"""Headline tables of round 2 from results/round2/results_r2.csv (+ bootstrap_ci.json when present) -> headline_r2.md.

  python scripts/round2/headline_r2.py

Every number is read from those files (nothing typed by hand). LM rows: dev-tuned weight on the 0.1-1.5 grid,
same 21,000-word graphs for every system. Groups: 10h (headline), 1h, full, P0 (from scratch).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/round2"
GROUPS = [
    ("10 h (headline: same data, same graphs)", ["fa_S2r_10h_bpe500_id_s0", "fa_P1-lg2p_10h_s0", "fa_P1-lvow_10h_s0"]),
    ("1 h", ["fa_S2r_1h_bpe500_id_s0", "fa_P1-lg2p_1h_s0", "fa_P1-lvow_1h_s0"]),
    ("full (77.7 h; S2 full = the round-1 model re-decoded with the round-2 graphs)",
     ["fa_S2_full_bpe500_s0", "fa_P1-lg2p_full_s0", "fa_P1-lvow_full_s0", "fa_P0-lg2p_full_s0"]),
    ("P0: phone CTC from scratch (no Whistle), 10 h", ["fa_P0-lg2p_10h_s0", "fa_P0-lvow_10h_s0"]),
]
NAME = {"S2r": "S2 rerun (BPE500, Whistle init)", "S2": "S2 (round-1 model)", "P1-lg2p": "P1 L-G2P",
        "P1-lvow": "P1 L-vow", "P0-lg2p": "P0 L-G2P", "P0-lvow": "P0 L-vow"}


def label(run: str) -> str:
    return NAME[run.split("_")[1]]


def main() -> None:
    rows = {(r["run_id"], r["set"], r["decoding"].split()[0]): r
            for r in csv.DictReader((R / "results_r2.csv").open(encoding="utf-8"))}
    bj = R / "bootstrap_ci.json"
    boot = json.loads(bj.read_text()) if bj.exists() else {"systems": {}, "pairs": []}
    md = ["# Round 2 headline results", "",
          "LM decode: 21,000-word graphs, LM weight tuned on dev over 0.1-1.5 (step 0.1, early stop after 3 rises),",
          "applied to test. 95% CI: utterance bootstrap on test (results/round2/bootstrap_ci.md). PER: greedy phone",
          "output vs the run's own lexicon labels. No-LM: every word cost 0 (WER > 100% = word splitting, see REPORT).", ""]
    for title, runs in GROUPS:
        md += [f"## {title}", "",
               "| system | LM wt | dev WER | test WER | 95% CI | test WER (ZWNJ=space) | test CER | test CER seg-free "
               "| test S / D / I | greedy test PER | no-LM test WER |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for run in runs:
            if (run, "test", "lm") not in rows:
                md.append(f"| {label(run)} | not scored yet | | | | | | | | | |")
                continue
            d, t, g, n = (rows[(run, "dev", "lm")], rows[(run, "test", "lm")], rows[(run, "test", "greedy")],
                          rows[(run, "test", "nolm")])
            c = boot["systems"].get(run, {}).get("lm_wer", {}).get("ci95")
            md.append(f"| {label(run)} | {t['lm_weight']} | {d['wer']} | **{t['wer']}** | "
                      f"{f'{c[0]}–{c[1]}' if c else '–'} | {t['wer_zwnj_sp']} | {t['cer']} | {t['cer_segfree']} | "
                      f"{t['sub']} / {t['del']} / {t['ins']} | {g['per'] or '–'} | {n['wer']} |")
        md.append("")
    if boot["pairs"]:
        md += ["## Paired differences (test LM WER, bootstrap)", "", "| A | B | A − B | 95% CI |", "|---|---|---|---|"]
        for p in boot["pairs"]:
            if not p.get("missing"):
                md.append(f"| {label(p['a'])} {p['a'].split('_')[2]} | {label(p['b'])} {p['b'].split('_')[2]} | "
                          f"{p['diff']:+.2f} | {p['ci95'][0]:+.2f} to {p['ci95'][1]:+.2f} |")
        md.append("")
    (R / "headline_r2.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
