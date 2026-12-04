#!/usr/bin/env python3
"""Step 3: Prof. Ou's final 27-phone set (docs/lang_process_eng.md section 4) vs the L-G2P and L-vow inventories,
and how often each L-vow-only phone occurs in the training labels.

  python scripts/round2/phone_inventory_r2.py   (after build_lexicons.py and step3_graphs.py)
    -> results/round2/phone_inventory_r2.{json,md}
Phone sets are read from DATA/lexicon/<lex>/lexicon_lm.txt (the units of the trained models); label counts from
DATA/lexicon/<lex>/labels/train_{1h,10h,full}.phn (token counts; % of all phone tokens in that label file).
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from persian_asr import catrun, lexicon  # noqa: E402


def ou_section4() -> list[tuple[str, int]]:
    doc = ROOT / "docs/lang_process_eng.md"
    out, on = [], False
    for n, l in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
        if l.startswith("## "):
            on = l.startswith("## 4.")
            continue
        m = re.match(r"\| `([^`]+)` \|", l)
        if on and m:
            out.append((m.group(1), n))
    return out


def main() -> None:
    D = catrun.DATA
    ou = ou_section4()
    ou_set = [p for p, _ in ou]
    assert len(ou_set) == 27 and set(ou_set) == set(lexicon.OU_PHONE_SET_27), ou_set
    inv = {lx: {p for l in (D / "lexicon" / lx / "lexicon_lm.txt").open(encoding="utf-8") for p in l.split()[1:]}
           for lx in ("lg2p", "lvow")}
    res = {"ou_set": [{"phone": p, "doc_line": f"docs/lang_process_eng.md:{n}", "in_L-G2P": p in inv["lg2p"],
                       "in_L-vow": p in inv["lvow"]} for p, n in ou],
           "n_phones": {k: len(v) for k, v in inv.items()},
           "ou_absent_from_L-G2P": [p for p in ou_set if p not in inv["lg2p"]],
           "ou_absent_from_L-vow": [p for p in ou_set if p not in inv["lvow"]],
           "L-G2P_not_in_ou": sorted(inv["lg2p"] - set(ou_set)),
           "L-vow_not_in_ou": sorted(inv["lvow"] - set(ou_set)),
           "L-vow_only": sorted(inv["lvow"] - inv["lg2p"]), "L-G2P_only": sorted(inv["lg2p"] - inv["lvow"]),
           "train_label_counts": {}}
    for s in ("train_1h", "train_10h", "train_full"):
        c = collections.Counter(p for l in (D / "lexicon/lvow/labels" / f"{s}.phn").open(encoding="utf-8")
                                for p in l.rstrip("\n").split("\t", 1)[-1].split())
        tot = sum(c.values())
        res["train_label_counts"][s] = {"phone_tokens": tot, **{p: {"count": c[p], "pct": round(100 * c[p] / tot, 2)}
                                                               for p in res["L-vow_only"]}}
    out = ROOT / "results/round2/phone_inventory_r2"
    out.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [f"Prof. Ou's section-4 set: 27 phones. L-G2P: {len(inv['lg2p'])} phones; L-vow: {len(inv['lvow'])} phones.", "",
          f"- Ou phones absent from L-G2P: {' '.join(res['ou_absent_from_L-G2P']) or '-'}",
          f"- Ou phones absent from L-vow: {' '.join(res['ou_absent_from_L-vow']) or '-'}",
          f"- L-G2P phones not in Ou's set: {' '.join(res['L-G2P_not_in_ou']) or '-'}",
          f"- L-vow phones not in Ou's set: {' '.join(res['L-vow_not_in_ou']) or '-'}", "",
          "L-vow-only phones in the L-vow training labels (count, % of phone tokens):", "",
          "| phone | train_1h | train_10h | train_full |", "|---|---|---|---|"]
    for p in res["L-vow_only"]:
        md.append(f"| {p} | " + " | ".join(f"{res['train_label_counts'][s][p]['count']:,} ({res['train_label_counts'][s][p]['pct']}%)"
                                           for s in ("train_1h", "train_10h", "train_full")) + " |")
    md.append("| all phone tokens | " + " | ".join(f"{res['train_label_counts'][s]['phone_tokens']:,}"
                                                  for s in ("train_1h", "train_10h", "train_full")) + " |")
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
