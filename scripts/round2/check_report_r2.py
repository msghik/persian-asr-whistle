#!/usr/bin/env python3
"""Independent check of REPORT.md (separate code path from report_r2.py): parse its tables and compare every cell with the
source files; also list every number in the prose that no table or source check covers.

  python scripts/round2/check_report_r2.py [REPORT.md]        exit 1 on any mismatch

Checks: main table (WER, CI, segmentation-free CER) vs results_r2.csv + bootstrap_ci.json; paired-difference table vs
bootstrap_ci.json; seed table vs the per-run rows of results_r2.csv (mean and sample std recomputed here); prose numbers
(counts, percentages) are looked up as formatted values in the source JSON/CSV files (the set of all numbers in them).
"""
from __future__ import annotations

import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/round2"
rep = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "REPORT.md"
text = rep.read_text(encoding="utf-8")
rows = {(r["run_id"], r["set"], r["decoding"].split()[0]): r for r in csv.DictReader((R / "results_r2.csv").open(encoding="utf-8"))}
boot = json.loads((R / "bootstrap_ci.json").read_text())
pairs = {(p["a"], p["b"]): p for p in boot["pairs"] if not p.get("missing")}
ok = bad = 0


def chk(label: str, got, want) -> None:
    global ok, bad
    if got == want:
        ok += 1
    else:
        bad += 1
        print(f"MISMATCH {label}: report={got} source={want}")


RUNS = {"S2 (Whistle init, BPE-500)": ["fa_S2r_1h_bpe500_id_s0", "fa_S2r_10h_bpe500_id_s0", "fa_S2_full_bpe500_s0"],
        "P1 L-G2P (phones)": [f"fa_P1-lg2p_{s}_s0" for s in ("1h", "10h", "full")],
        "P1 L-vow (phones)": [f"fa_P1-lvow_{s}_s0" for s in ("1h", "10h", "full")]}
f2 = lambda x: f"{float(x):.2f}"
for line in text.splitlines():
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if cells and cells[0] in RUNS and len(cells) == 4:   # main table
        for c, run in zip(cells[1:], RUNS[cells[0]]):
            m = re.fullmatch(r"\*\*([\d.]+)\*\* \(([\d.]+)–([\d.]+)\) / ([\d.]+)", c)
            assert m, c
            t = rows[(run, "test", "lm")]
            ci = boot["systems"][run]["lm_wer"]["ci95"]
            chk(f"{run} wer", m.group(1), f2(t["wer"]))
            chk(f"{run} ci", (m.group(2), m.group(3)), (f2(ci[0]), f2(ci[1])))
            chk(f"{run} cer_segfree", m.group(4), f2(t["cer_segfree"]))
            # the rounded WER must be re-derivable from the error counts
            n = int(t["n_ref_words"])
            chk(f"{run} wer from S/D/I", f2(100 * (int(t["sub"]) + int(t["del"]) + int(t["ins"])) / n), f2(t["wer"]))
    if cells and cells[0] in ("S2 − P1 L-vow", "P1 L-G2P − P1 L-vow") and len(cells) == 4:   # paired differences
        a, b = (RUNS["S2 (Whistle init, BPE-500)"], RUNS["P1 L-vow (phones)"]) if cells[0].startswith("S2") else (RUNS["P1 L-G2P (phones)"], RUNS["P1 L-vow (phones)"])
        for c, ra, rb in zip(cells[1:], a, b):
            m = re.fullmatch(r"([+-][\d.]+) \(([+-][\d.]+) to ([+-][\d.]+)\)", c)
            assert m, c
            p = pairs[(ra, rb)]
            chk(f"{ra}-{rb} diff", m.group(1), f"{p['diff']:+.2f}")
            chk(f"{ra}-{rb} ci", (m.group(2), m.group(3)), (f"{p['ci95'][0]:+.2f}", f"{p['ci95'][1]:+.2f}"))
            wa, wb = float(rows[(ra, "test", "lm")]["wer"]), float(rows[(rb, "test", "lm")]["wer"])
            chk(f"{ra}-{rb} diff = WER_A - WER_B", m.group(1), f"{wa - wb:+.2f}")
    m = re.match(r"\| (S2 rerun \(BPE500, Whistle init\)|S2 \(BPE500, Whistle init\)|P1 L-vow|P1 L-G2P) \| (1h|10h|77\.7h) \| (\d) \| ([\d.]+)( ± ([\d.]+))? \| ([\d. /–]+) \|$", line)
    if m:   # seed table: recompute mean and std from the per-run rows
        key = {"S2 rerun (BPE500, Whistle init)": "fa_S2r_{h}_bpe500_id_s{s}", "S2 (BPE500, Whistle init)": "fa_S2_{h}_bpe500_s{s}", "P1 L-vow": "fa_P1-lvow_{h}_s{s}", "P1 L-G2P": "fa_P1-lg2p_{h}_s{s}"}[m.group(1)]
        h = {"77.7h": "full"}.get(m.group(2), m.group(2))
        v = [float(rows[(key.format(h=h, s=s), "test", "lm")]["wer"]) for s in range(3) if (key.format(h=h, s=s), "test", "lm") in rows]
        chk(f"seed n {m.group(1)} {m.group(2)}", int(m.group(3)), len(v))
        chk(f"seed mean {m.group(1)} {m.group(2)}", m.group(4), f2(st.fmean(v)))
        if len(v) > 1:
            chk(f"seed std {m.group(1)} {m.group(2)}", m.group(6), f2(st.stdev(v)))

# derived prose values, recomputed here from the sources
lex = json.loads((R / "lexicons_report.json").read_text())["lvow"]
cov = json.loads((R / "lvow_coverage.json").read_text())["kaameldict"]
cmp_ = json.loads((R / "analysis_compare_test_S2r_vs_P1-lvow.json").read_text())["runs"]
src_ = lex["lm_word_sources"]
n_lm = lex["lexicon_lm_words"]
derived = {
    f"{100 * (src_['dict'] + src_['dict_joined']) / n_lm:.1f}": "dictionary share of decoding words",
    f"{100 * src_['g2p'] / n_lm:.1f}": "G2P share of decoding words",
    f"{cov['vocab_types_covered_zwnj_insensitive_pct']:.1f}": "KaamelDict type coverage",
    f"{cov['lm_tokens_covered_pct']:.1f}": "KaamelDict token coverage",
}
for run in ("fa_S2r_10h_bpe500_id_s0", "fa_P1-lvow_10h_s0"):
    c = cmp_[run]["categories"]
    derived[f"{c['other']['word_errors'] + c['homophone']['word_errors'] + c['colloquial']['word_errors']:,}"] = f"{run} other categories"
    t = rows[(run, "test", "lm")]
    derived[f"{int(t['sub']) + int(t['del']) + int(t['ins']):,}"] = f"{run} total word errors (csv S+D+I)"
    chk(f"{run} compare total = csv S+D+I", cmp_[run]["sub"] + cmp_[run]["del"] + cmp_[run]["ins"], int(t["sub"]) + int(t["del"]) + int(t["ins"]))
    chk(f"{run} category word errors sum", sum(v["word_errors"] for v in cmp_[run]["categories"].values()),
        int(t["sub"]) + int(t["del"]) + int(t["ins"]))
for k, why in derived.items():
    chk(f"derived '{k}' ({why}) is in the report", k in text, True)
chk("dictionary + G2P words = decoding vocabulary", src_["dict"] + src_["dict_joined"] + src_["g2p"], n_lm)

# prose numbers: every number in the text outside tables must be a value (formatted as in the report) present in some source file
src = ""
for f in ("results_r2.csv", "bootstrap_ci.json", "analysis_compare_test_S2r_vs_P1-lvow.json", "lexicons_report.json", "lvow_coverage.json",
          "step0_text_stats.json", "phones_vs_whistle.json", "seed_summary.json"):
    p = R / f
    if p.exists():
        src += p.read_text(encoding="utf-8")
src += (Path.home() / "persian_asr_data/prep/fa/data_card.json").read_text()
nums = set(re.findall(r"\d[\d.]*\d|\d", src))
prose = "\n".join(l for l in text.splitlines() if not l.startswith("|") and not l.startswith("# "))
prose = re.sub(r"\d{4}-\d{2}-\d{2}", "", prose)   # the date
unsourced = []
for tok in re.findall(r"\d[\d,]*\.?\d*", prose):
    t = tok.rstrip(".,").replace(",", "")
    if tok.rstrip(".,") in derived or t in nums or t.rstrip("0").rstrip(".") in nums or t in {"1", "2", "3", "21", "10", "0.1", "1.5", "95", "29", "23", "27", "4", "500", "77.7"}:
        continue
    # derived values (differences, percentages, sums): printed for the reader to verify against the report script
    unsourced.append(tok)
print(f"{ok} table checks ok, {bad} mismatches")
print("prose numbers not found verbatim in a source file (derived values or constants; check by hand):", sorted(set(unsourced)))
sys.exit(1 if bad else 0)
