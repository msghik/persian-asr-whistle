#!/usr/bin/env python3
"""Step 0 (round 2): which LanguageNet model did Prof. Ou's pipeline use, does its symbol table contain ZWNJ,
and the 50 most frequent training words through L-G2P.

  python scripts/round2/step0_g2p_check.py [--data ~/persian_asr_data] [--tools /root/persian_asr_local/tools]

Writes results/round2/step0_g2p_check.json and results/round2/step0_top50_lg2p.tsv. The tsv gets a reference
pronunciation column filled by hand afterwards (see PROGRESS.md), so the missing-short-vowel marks are not
computed here.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from persian_asr import decoding, lexicon  # noqa: E402

ZWNJ = "‌"


def ou_section2_examples() -> list[tuple[str, str]]:
    """(word, raw G2P labeling) rows of the section-2 review table in docs/lang_process_eng.md."""
    md = (ROOT / "docs/lang_process_eng.md").read_text(encoding="utf-8")
    sec = md.split("## 2. Phoneme Review", 1)[1].split("## 3.", 1)[0]
    rows = []
    for line in sec.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and cells[1] and not cells[1].startswith("-") and cells[1] != "word":
            rows.append((cells[1], " ".join(cells[2].replace("`", "").split())))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("PERSIAN_ASR_DATA", str(Path.home() / "persian_asr_data")))
    ap.add_argument("--tools", default="/root/persian_asr_local/tools")
    a = ap.parse_args()
    data, tools = Path(a.data), Path(a.tools)
    binary = tools / "phonetisaurus/bin/phonetisaurus-g2pfst"
    model = tools / "g2ps/models/persian_2_2_2.fst"
    out = ROOT / "results/round2"
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {"model": str(model.relative_to(tools)), "binary": str(binary)}

    # 1. input symbol table: does it contain U+200C?
    isyms = Path("/tmp/persian_2_2_2.isyms")
    subprocess.run([str(tools / "openfst/bin/fstsymbols"), f"--save_isymbols={isyms}", str(model), "/dev/null"], check=True)
    syms = [l.split("\t")[0] for l in isyms.read_text(encoding="utf-8").splitlines() if l.strip()]
    graphemes = sorted({g for s in syms for g in re.split(r"[|]", s) if g})
    res["isymbols_count"] = len(syms)
    res["isymbols_graphemes"] = graphemes
    res["isymbols_contain_zwnj"] = any(ZWNJ in s for s in syms)
    osyms = Path("/tmp/persian_2_2_2.osyms")
    subprocess.run([str(tools / "openfst/bin/fstsymbols"), f"--save_osymbols={osyms}", str(model), "/dev/null"], check=True)
    ophones = sorted({p for l in osyms.read_text(encoding="utf-8").splitlines() if l.strip()
                      for p in l.split("\t")[0].split("|") if p})
    res["osymbols_phones"] = ophones

    # 2. does persian_2_2_2 reproduce the student's raw labels in Prof. Ou's section-2 table?
    ex = ou_section2_examples()
    g = lexicon.phonetisaurus_batch(binary, model, [w.replace(ZWNJ, "") for w, _ in ex])
    cmp_rows = []
    for w, lab in ex:
        got = g.get(w.replace(ZWNJ, ""), [(None, "")])[0][1]
        cmp_rows.append({"word": w, "ou_doc_label": lab, "persian_2_2_2": got, "identical": got == lab})
    res["ou_doc_examples"] = cmp_rows
    res["ou_doc_examples_identical"] = f"{sum(r['identical'] for r in cmp_rows)}/{len(cmp_rows)}"

    # 3. 50 most frequent words of the training pool through L-G2P (joined input; also split-at-ZWNJ input)
    train = decoding.read_text(data / "prep/fa/train_full/text")
    cnt = collections.Counter(w for t in train.values() for w in t.split())
    top = [w for w, _ in cnt.most_common(50)]
    joined = lexicon.phonetisaurus_batch(binary, model, [w.replace(ZWNJ, "") for w in top])
    parts = sorted({p for w in top if ZWNJ in w for p in w.split(ZWNJ) if p})
    split_out = lexicon.phonetisaurus_batch(binary, model, parts) if parts else {}
    rows = []
    for w in top:
        raw = joined.get(w.replace(ZWNJ, ""), [(None, "")])[0][1]
        split_raw = (" ".join(split_out.get(p, [(None, "")])[0][1] for p in w.split(ZWNJ) if p)
                     if ZWNJ in w else "")
        rows.append({"word": w, "count": cnt[w], "has_zwnj": ZWNJ in w, "g2p_raw_joined": raw,
                     "l_g2p": lexicon.l_g2p_pron(w, raw), "g2p_raw_split": split_raw})
    res["top50_with_zwnj"] = sum(r["has_zwnj"] for r in rows)
    res["top50_share_of_tokens_pct"] = round(100 * sum(r["count"] for r in rows) / sum(cnt.values()), 2)
    with (out / "step0_top50_lg2p.tsv").open("w", encoding="utf-8") as f:
        f.write("rank\tword\tcount\tg2p_raw\tl_g2p\tg2p_raw_split_at_zwnj\n")
        for i, r in enumerate(rows, 1):
            f.write(f"{i}\t{r['word']}\t{r['count']}\t{r['g2p_raw_joined']}\t{r['l_g2p']}\t{r['g2p_raw_split']}\n")
    (out / "step0_g2p_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("ou_doc_examples",)}, ensure_ascii=False))
    for r in cmp_rows:
        print("OU" if r["identical"] else "--", r["word"], "|", r["ou_doc_label"], "|", r["persian_2_2_2"])
    print((out / "step0_top50_lg2p.tsv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
