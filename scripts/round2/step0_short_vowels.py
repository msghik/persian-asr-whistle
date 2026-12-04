#!/usr/bin/env python3
"""Step 0: mark missing short vowels in the 50-word L-G2P check against the (unverified) reference sheet.
  python scripts/round2/step0_short_vowels.py  -> results/round2/step0_top50_marked.tsv (+ summary on stdout)"""
import csv, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from persian_asr import label_errors as le  # noqa: E402
R = ROOT / "results/round2"
ref = {r["word"]: r["reference"] for r in csv.DictReader((l for l in (R / "step0_top50_reference.tsv").open(encoding="utf-8") if not l.startswith("#")), delimiter="\t")}
rows = list(csv.DictReader((R / "step0_top50_lg2p.tsv").open(encoding="utf-8"), delimiter="\t"))
tot, marked, out = {}, 0, []
for r in rows:
    c = le.classify(ref[r["word"]], r["l_g2p"])
    for k, v in c.items():
        tot[k] = tot.get(k, 0) + v
    m = c["missing_short_vowel"] > 0
    marked += m
    tok = int(r["count"])
    out.append({**r, "reference_unverified": ref[r["word"]], "missing_short_vowel": "YES" if m else "",
                "missing_vowels": " ".join(f"{v}x{c['missing_'+v]}" for v in ("æ", "e", "o") if c["missing_" + v]),
                "j_vs_i": c["j_vs_i"], "o_vs_u_v": c["o_vs_u_v"],
                "other_edits": c["other_sub"] + c["other_del"] + c["other_ins"]})
with (R / "step0_top50_marked.tsv").open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]), delimiter="\t"); w.writeheader(); w.writerows(out)
tok_all = sum(int(r["count"]) for r in rows)
tok_marked = sum(int(r["count"]) for r in out if r["missing_short_vowel"])
summ = {"words": len(rows), "words_missing_short_vowel": marked, "token_share_of_top50_marked_pct": round(100 * tok_marked / tok_all, 2),
        "totals": tot, "reference": "results/round2/step0_top50_reference.tsv (annotator: Claude, UNVERIFIED)"}
(R / "step0_top50_marked_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(summ, ensure_ascii=False))
