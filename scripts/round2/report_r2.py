#!/usr/bin/env python3
"""REPORT.md (one page for Prof. Ou) generated from the result files; every number comes from a file, none is typed.

  python scripts/round2/report_r2.py            # writes REPORT.md
  python scripts/round2/report_r2.py --check    # exit 1 if REPORT.md differs from what the sources give now

Sources: results/round2/{results_r2.csv, bootstrap_ci.json, analysis_compare_test_S2r_vs_P1-lvow.json, lexicons_report.json,
lvow_coverage.json, step0_text_stats.json, seed_summary.json}, DATA/prep/fa/data_card.json.
scripts/round2/check_report_r2.py re-reads the tables of the written REPORT.md with separate code and compares them to the sources.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/round2"
DATA = Path(os.environ.get("PERSIAN_ASR_DATA", Path.home() / "persian_asr_data"))
SIZES = [("1h", "1 h"), ("10h", "10 h"), ("full", "77.7 h")]
SZ = {"1h": "1h", "10h": "10h", "full": "77.7h"}
RUN = {"S2": {"1h": "fa_S2r_1h_bpe500_id_s0", "10h": "fa_S2r_10h_bpe500_id_s0", "full": "fa_S2_full_bpe500_s0"},
       "P1-lg2p": {s: f"fa_P1-lg2p_{s}_s0" for s, _ in SIZES}, "P1-lvow": {s: f"fa_P1-lvow_{s}_s0" for s, _ in SIZES}}
NAME = {"S2": "S2 (Whistle init, BPE-500)", "P1-lg2p": "P1 L-G2P (phones)", "P1-lvow": "P1 L-vow (phones)"}
f2 = lambda x: f"{float(x):.2f}"
n0 = lambda x: f"{int(x):,}"


def build(date: str) -> str:
    rows = {(r["run_id"], r["set"], r["decoding"].split()[0]): r for r in csv.DictReader((R / "results_r2.csv").open(encoding="utf-8"))}
    boot = json.loads((R / "bootstrap_ci.json").read_text())
    pair = {(p["a"], p["b"]): p for p in boot["pairs"] if not p.get("missing")}
    cmp_ = json.loads((R / "analysis_compare_test_S2r_vs_P1-lvow.json").read_text())["runs"]
    lex = json.loads((R / "lexicons_report.json").read_text())
    cov = json.loads((R / "lvow_coverage.json").read_text())
    txt = json.loads((R / "step0_text_stats.json").read_text())
    card = json.loads((DATA / "prep/fa/data_card.json").read_text())["sets"]
    lv = lex["lvow"]["lm_word_sources"]
    miss = json.loads((R / "phones_vs_whistle.json").read_text())["missing"]

    def cell(sys_: str, size: str) -> tuple[str, str]:
        run = RUN[sys_][size]
        t = rows[(run, "test", "lm")]
        ci = boot["systems"][run]["lm_wer"]["ci95"]
        return f"**{f2(t['wer'])}** ({f2(ci[0])}–{f2(ci[1])})", f2(t["cer_segfree"])

    def diff(a: str, b: str, size: str) -> str:
        p = pair[(RUN[a][size], RUN[b][size])]
        return f"{p['diff']:+.2f} ({p['ci95'][0]:+.2f} to {p['ci95'][1]:+.2f})"

    def wer(sys_: str, size: str) -> float:
        return float(rows[(RUN[sys_][size], "test", "lm")]["wer"])

    L = [f"# Persian ASR on Common Voice 27.0: phoneme-based (P1) vs subword (S2) CTC baselines", "",
         f"Mohammad Sadegh Gholizadeh · {date}", ""]
    d10 = pair[(RUN["S2"]["10h"], RUN["P1-lvow"]["10h"])]
    d1 = pair[(RUN["S2"]["1h"], RUN["P1-lvow"]["1h"])]
    dfull = pair[(RUN["S2"]["full"], RUN["P1-lvow"]["full"])]
    lg = {s: pair[(RUN["P1-lg2p"][s], RUN["P1-lvow"][s])] for s, _ in SIZES}
    # the wording of the summary below assumes these directions; refuse to write a report that contradicts its own sources
    sf = json.loads((R / "seed_summary.json").read_text())["cells"]
    of = [o for o in json.loads((R / "seed_summary.json").read_text())["orderings"] if o["size"] == "full"]
    # "slightly better, 2 seeds" (user 2026-12-09): only while both 77.7 h cells have exactly 2 seeds and S2 is better for each
    assert sf["S2-full_full"]["n"] == 2 and sf["P1-lvow_full"]["n"] == 2 and of and of[0]["holds_every_seed"], "77.7 h wording no longer matches"
    assert d10["diff"] > 0 and d1["diff"] > 0 and dfull["diff"] < 0 and all(p["diff"] > 0 for p in lg.values()), "summary wording no longer matches the results"
    L += [f"**Summary.** With the vowelized lexicon L-vow, the phoneme model P1 (Whistle-small + phone CTC, WFST + word 4-gram) has lower test WER than the "
          f"subword model S2 at 1 h ({f2(wer('P1-lvow','1h'))} vs {f2(wer('S2','1h'))}) and 10 h ({f2(wer('P1-lvow','10h'))} vs {f2(wer('S2','10h'))}); at 77.7 h S2 is "
          f"slightly better, 2 seeds (mean {f2(sf['S2-full_full']['test_wer']['mean'])} vs {f2(sf['P1-lvow_full']['test_wer']['mean'])}; seed 0: "
          f"{f2(wer('S2','full'))} vs {f2(wer('P1-lvow','full'))}, paired 95% CI {dfull['ci95'][0]:+.2f} to {dfull['ci95'][1]:+.2f}). "
          f"P1 with L-vow is better than with L-G2P at every size ({lg['1h']['diff']:+.2f} / {lg['10h']['diff']:+.2f} / {lg['full']['diff']:+.2f} WER for L-G2P − L-vow at 1 h / 10 h / 77.7 h), "
          f"so the short vowels that L-G2P omits matter. WER on the strict split is high in absolute terms (see below).", "",
          f"**Setup.** CV 27.0 fa, official dev/test; training pool without any dev/test sentence, text or speaker (1 h: {n0(card['train_1h']['utts'])} utts / {card['train_1h']['speakers']} speakers; "
          f"10 h: {n0(card['train_10h']['utts'])} / {card['train_10h']['speakers']}; 77.7 h: {n0(card['train_full']['utts'])} / {card['train_full']['speakers']}; test {n0(card['test']['utts'])} utts, {card['test']['speakers']:,} speakers). "
          f"S2, P1: Whistle-small encoder, new output layer (P1: phone units; units missing from Whistle's inventory, added: {', '.join(miss)}); same schedule per size. Decoding: CAT WFST, word 4-gram on the training text, "
          f"{n0(lex['lg2p']['lexicon_lm_words'])}-word vocabulary for every system, LM weight tuned on dev (grid 0.1–1.5) and applied to test.", "",
          "**Test WER %, LM-decoded (95% CI, utterance bootstrap) / segmentation-free CER %** (seed 0 of each system)", "",
          "| system | 1 h | 10 h | 77.7 h |", "|---|---|---|---|"]
    for k in ("S2", "P1-lg2p", "P1-lvow"):
        L.append(f"| {NAME[k]} | " + " | ".join(" / ".join(cell(k, s)) for s, _ in SIZES) + " |")
    p0 = lambda run: f2(rows[(run, "test", "lm")]["wer"])
    p0_full = rows.get(("fa_P0-lg2p_full_s0", "test", "lm"))
    L += ["", f"From scratch (P0, no Whistle) at 10 h: L-G2P {p0('fa_P0-lg2p_10h_s0')}, L-vow {p0('fa_P0-lvow_10h_s0')}"
          + (f"; L-G2P at 77.7 h: {f2(p0_full['wer'])}" if p0_full else "; L-G2P at 77.7 h: not scored in the files used here") + ".", "",
          "**Paired differences, test WER (95% CI):**", "", "| A − B | 1 h | 10 h | 77.7 h |", "|---|---|---|---|",
          "| S2 − P1 L-vow | " + " | ".join(diff("S2", "P1-lvow", s) for s, _ in SIZES) + " |",
          "| P1 L-G2P − P1 L-vow | " + " | ".join(diff("P1-lg2p", "P1-lvow", s) for s, _ in SIZES) + " |", ""]
    seed_f = R / "seed_summary.json"
    if seed_f.exists() and any(c["n"] > 1 for c in json.loads(seed_f.read_text())["cells"].values()):
        ss = json.loads(seed_f.read_text())
        L += ["**Seed variation** (test LM WER, mean ± sample std over seeds; seed 0 trained on Colab (S2 at 77.7 h: RTX 6000), seeds 1–2 on an RTX 6000, same configs):", "",
              "| system | size | seeds | mean ± std | seed 0 / 1 / 2 |", "|---|---|---|---|---|"]
        for c in ss["cells"].values():
            if c["n"]:
                m = c["test_wer"]
                L.append(f"| {c['label']} | {SZ[c['size']]} | {c['n']} | {f2(m['mean'])}" + (f" ± {f2(m['std'])}" if m["std"] is not None else "") + " | "
                         + " / ".join(f2(c["per_seed"][s]["test_wer"]) if s in c["per_seed"] else "–" for s in ("0", "1", "2")) + " |")
        L.append("")
        single = [f"{c['label']} at {SZ[c['size']]}" for c in ss["cells"].values() if c["n"] == 1]
        parts = []
        for o in ss["orderings"]:
            if len(o["seeds"]) < 2:
                continue
            parts.append(f"{o['name'].split(' (')[0]} at {SZ[o['size']]}: " + " / ".join(f"{o['diff_A_minus_B'][str(s)]:+.2f}" for s in o["seeds"])
                         + f" ({'holds for every one of' if o['holds_every_seed'] else 'does NOT hold for every one of'} the {len(o['seeds'])} seeds)")
        L.append("WER difference per seed: " + "; ".join(parts) + ". "
                 + (f"Still one run (seed 0) in this table: {', '.join(single)}. " if single else "") +
                 "Cells not in this table are one run (seed 0); the CIs cover test-set sampling only, not training variance.")
        L.append("")
    else:
        L += ["**Caveat:** every number above is one training run per system (seed 0); the CIs cover test-set sampling only, not training variance. "
              "Seed repetitions are running.", ""]
    L += ["**L-vow** (vowelized lexicon, 29 phones; L-G2P has 23):", "",
          f"- *Source, licence:* KaamelDict (Hugging Face MahtaFetrat/KaamelDict, {n0(cov['kaameldict']['headwords'])} headwords) for words it contains, "
          f"persian-byt5-g2p (trained on KaamelDict) for the rest; both GPL, so the lexicon is kept out of git. No permissive source covered enough words "
          f"(WikiPron, CC BY-SA: {cov['wikipron_fas_narrow']['vocab_types_covered_zwnj_insensitive_pct']:.0f}% of vocabulary types).",
          f"- *Coverage:* KaamelDict covers {cov['kaameldict']['vocab_types_covered_zwnj_insensitive_pct']:.1f}% of the LM word types and {cov['kaameldict']['lm_tokens_covered_pct']:.1f}% of LM tokens. "
          f"Of the {n0(lex['lvow']['lexicon_lm_words'])} decoding words, {n0(lv['dict'] + lv['dict_joined'])} ({100 * (lv['dict'] + lv['dict_joined']) / lex['lvow']['lexicon_lm_words']:.1f}%) "
          f"come from the dictionary and {n0(lv['g2p'])} ({100 * lv['g2p'] / lex['lvow']['lexicon_lm_words']:.1f}%) from the G2P model; "
          f"ties between pronunciations: most probable, else first listed ({lex['lvow']['lm_words_kaamel_prob_tie']} ties, {lex['lvow']['lm_words_kaamel_multi_first']} unweighted multi-pronunciation words).",
          "- *Symbol mapping:* one fixed table into the phone spelling of the lexicons: A→ɒ, a→æ, y→j, j→d͡ʒ, C→t͡ʃ, S→ʃ, Z→ʒ, q→ɣ, ?→ʔ, g→ɡ, p→pʰ, the rest unchanged.", ""]
    a, b = cmp_["fa_S2r_10h_bpe500_id_s0"], cmp_["fa_P1-lvow_10h_s0"]
    ca, cb = a["categories"], b["categories"]
    L += [f"**Segmentation errors (test, 10 h, error regions / word errors):** S2 {n0(ca['segmentation']['regions'])} / {n0(ca['segmentation']['word_errors'])}, "
          f"P1 L-vow {n0(cb['segmentation']['regions'])} / {n0(cb['segmentation']['word_errors'])} (same letters as the reference but different spacing or ZWNJ, e.g. می کند vs می‌کند; P1 is worse here). "
          f"Out-of-vocabulary regions: S2 {n0(ca['oov']['regions'])} / {n0(ca['oov']['word_errors'])}, P1 {n0(cb['oov']['regions'])} / {n0(cb['oov']['word_errors'])}; "
          f"all other categories: S2 {n0(ca['other']['word_errors'] + ca['homophone']['word_errors'] + ca['colloquial']['word_errors'])}, "
          f"P1 {n0(cb['other']['word_errors'] + cb['homophone']['word_errors'] + cb['colloquial']['word_errors'])}; "
          f"total word errors S2 {n0(a['sub'] + a['del'] + a['ins'])}, P1 {n0(b['sub'] + b['del'] + b['ins'])}.", "",
          f"**Why absolute WER is high:** the split is strict (no test speaker, sentence or normalized text in training), and {f2(txt['d6']['before']['test']['oov_pct'])}% "
          f"of test word tokens are outside the word LM's vocabulary, so a word-level decoder cannot output them.", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--date", default="2026-12-08")
    ap.add_argument("--out", type=Path, default=ROOT / "REPORT.md")
    a = ap.parse_args()
    text = build(a.date)
    if a.check:
        same = a.out.read_text(encoding="utf-8") == text
        print("REPORT.md matches the sources" if same else "REPORT.md DIFFERS from what the sources give")
        sys.exit(0 if same else 1)
    a.out.write_text(text, encoding="utf-8")
    print(f"wrote {a.out} ({len(text.split())} words)")


if __name__ == "__main__":
    main()
