#!/usr/bin/env python3
"""Step 3: which of our phones are missing from Whistle-small's output inventory (with file:line citations).

  python scripts/round2/phones_vs_whistle.py
    -> results/round2/whistle_small_units.txt   (the 75 units of THU-SPMI/whistle-small @83add329 tokenizer_mul10.tknz,
                                                 "index<TAB>unit", line n = index n-1; CAT LexiconTokenizer._units)
    -> results/round2/phones_vs_whistle.md / .json

Source of truth for the inventory: the CAT tokenizer shipped with the checkpoint (pretrained/whistle-small/
tokenizer_mul10.tknz; hyper-p "|V|": 75). For units present we also cite the first line of
pretrained/whistle-small/lexicon_mul10.txt that uses them.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    from cat.shared import tokenizer as tknz
    data = Path(os.environ.get("PERSIAN_ASR_DATA", str(Path.home() / "persian_asr_data")))
    wd = data / "pretrained/whistle-small"
    t = tknz.load(str(wd / "tokenizer_mul10.tknz"))
    units = sorted(t._units.items(), key=lambda x: x[1])
    assert len(units) == 75, len(units)
    out = ROOT / "results/round2"
    (out / "whistle_small_units.txt").write_text("".join(f"{i}\t{u}\n" for u, i in units), encoding="utf-8")
    unit_line = {u: i + 1 for u, i in units}
    first_lex_line: dict[str, int] = {}
    with (wd / "lexicon_mul10.txt").open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            for p in line.split()[1:]:
                first_lex_line.setdefault(p, n)
    rep = json.loads((out / "lexicons_report.json").read_text(encoding="utf-8"))
    rows, missing = [], []
    for ph in rep["phone_set_union"]:
        in_lex = {name: ph in rep[name]["phones"] for name in ("lg2p", "lvow")}
        if ph in unit_line:
            cite = (f"results/round2/whistle_small_units.txt:{unit_line[ph]}; "
                    f"pretrained/whistle-small/lexicon_mul10.txt:{first_lex_line.get(ph, '-')}")
        else:
            cite = "absent from results/round2/whistle_small_units.txt:1-75"
            missing.append(ph)
        rows.append({"phone": ph, "codepoints": " ".join(f"U+{ord(c):04X}" for c in ph), "in_whistle": ph in unit_line,
                     "in_L-G2P": in_lex["lg2p"], "in_L-vow": in_lex["lvow"], "citation": cite})
    near = {ph: [u for u, _ in units if u != ph and (u.startswith(ph[0]) or ph.startswith(u[0]))] for ph in missing}
    res = {"whistle_units": len(units), "our_phones_union": len(rows), "missing": missing,
           "missing_lg2p": [r["phone"] for r in rows if not r["in_whistle"] and r["in_L-G2P"]],
           "missing_lvow": [r["phone"] for r in rows if not r["in_whistle"] and r["in_L-vow"]],
           "similar_whistle_units_for_missing": near, "rows": rows}
    (out / "phones_vs_whistle.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    md = ["| phone | code points | Whistle-small | L-G2P | L-vow | citation |", "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['phone']} | {r['codepoints']} | {'yes' if r['in_whistle'] else '**missing**'} | "
                  f"{'x' if r['in_L-G2P'] else ''} | {'x' if r['in_L-vow'] else ''} | {r['citation']} |")
    md.append("")
    md.append(f"Missing from Whistle-small ({len(missing)}): {' '.join(missing) or '-'}")
    (out / "phones_vs_whistle.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print("whistle units:", " ".join(u for u, _ in units))


if __name__ == "__main__":
    main()
