#!/usr/bin/env python3
"""Round-2 error analysis (Colab CPU; reads the hypotheses written by decode_r2.py --stage score/lm).

  python scripts/round2/analyze_r2.py splits  RUN [RUN ...]          (no-LM vs LM: S/D/I + split-word insertions)
  python scripts/round2/analyze_r2.py compare RUN_A RUN_B --set test (error categories of two systems' LM decodes)
  -> results/round2/analysis_<name>.{json,md}

Word alignment: jiwer.process_words on the normalized texts (WER as written, as everywhere in round 2).

`splits`: for each run and set, S/D/I of nolm_r2.hyp and lm_r2_best.hyp; a *split word* is a reference word w for
which a run of >= 2 consecutive hypothesis words, inside the same error region of the alignment, joins (ZWNJ removed)
to w with ZWNJ removed. Each split of w into k words adds k-1 words; the share of insertions explained this way is
reported, with 10 example utterances (seed 20261205, among utterances that have a split; the most split-heavy
utterances are not cherry-picked).

`compare`: error regions = maximal runs of non-matching alignment chunks (substitutions, deletions, insertions that
are adjacent belong to one region). Each region gets the FIRST matching category, in this order:
  1 segmentation  - ref and hyp words of the region are equal once spaces and ZWNJ are removed (ZWNJ/space errors);
  2 oov           - the region contains a reference word outside the 21,000-word decoding vocabulary (word_list_r2);
  3 homophone     - a 1:1 substitution whose two words have the same L-vow pronunciation (different spelling, same
                    sound: what a phoneme model cannot separate without the LM; the brief's "homographs");
  4 colloquial    - a region of 1-2 reference and 1-2 hypothesis words that one of the colloquial<->formal rewrite
                    rules below maps one way or the other (heuristic, rules listed in the output);
  5 other.
Counts: regions and word errors (S+D+I inside the region), per category and system, plus the top pairs per category.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from persian_asr import catrun, decoding  # noqa: E402

ZWNJ = "‌"
SEED = 20261205
OUT = ROOT / "results" / "round2"

# Colloquial <-> formal rewrite rules (spoken Tehrani forms common in CV Persian prompts). A pair (a, b) is
# "colloquial" if applying one rule to a (anywhere / at the end, as given) yields b, or to b yields a.
COLLOQ_RULES = [
    ("ان", "ون", "any"),      # می‌دانم -> می‌دونم, آن -> اون (with آ below)
    ("آن", "اون", "any"),
    ("را", "رو", "word"),     # object marker
    ("را", "و", "suffix"),    # کتاب‌را -> کتابو
    (" است", "ه", "suffix"),  # خوب است -> خوبه (only inside merged words)
    ("است", "ه", "suffix"),
    ("خواهم", "خوام", "any"), ("خواهی", "خوای", "any"), ("خواهد", "خواد", "any"),
    ("خواهیم", "خوایم", "any"), ("خواهید", "خواید", "any"), ("خواهند", "خوان", "any"),
    ("گویم", "گم", "any"), ("گویی", "گی", "any"), ("گوید", "گه", "any"), ("گوییم", "گیم", "any"),
    ("گویید", "گید", "any"), ("گویند", "گن", "any"),
    ("شود", "شه", "any"), ("شوم", "شم", "any"), ("شوی", "شی", "any"), ("شوند", "شن", "any"),
    ("رود", "ره", "any"), ("روم", "رم", "any"), ("روی", "ری", "any"), ("روند", "رن", "any"),
    ("آید", "آد", "any"), ("آیم", "آم", "any"), ("آیی", "آی", "any"),
    ("دهد", "ده", "any"), ("دهم", "دم", "any"), ("دهی", "دی", "any"),
    ("ید", "ین", "suffix"),   # بروید -> برین
    ("اید", "این", "suffix"),
    ("هایش", "هاش", "suffix"), ("اش", "ش", "suffix"),
    ("یک", "یه", "word"), ("چه", "چی", "word"), ("که", "کی", "word"), ("این", "اینو", "word"), ("آن", "اونو", "word"),
    ("دیگر", "دیگه", "word"), ("اکنون", "الان", "word"), ("بله", "آره", "word"), ("نه", "نخیر", "word"),
]


def nz(s: str) -> str:
    return s.replace(ZWNJ, "")


def rule_maps(a: str, b: str) -> str | None:
    for x, y, where in COLLOQ_RULES:
        for src, dst in ((a, b), (b, a)):
            if where == "word" and src == x and dst == y:
                return f"{x}->{y}"
            if where == "suffix" and src.endswith(x) and src[: -len(x)] + y == dst:
                return f"-{x}->-{y}"
            if where == "any" and x in src and any(src[:i] + y + src[i + len(x):] == dst
                                                   for i in (m.start() for m in re.finditer(re.escape(x), src))):
                return f"{x}->{y}"
    return None


def regions(ref: list[str], hyp: list[str]):
    """Alignment -> list of (ref_words, hyp_words, n_sub, n_del, n_ins) for maximal non-matching regions."""
    import jiwer
    if not ref:
        return [([], hyp, 0, 0, len(hyp))] if hyp else []
    o = jiwer.process_words(" ".join(ref), " ".join(hyp) if hyp else "")
    out, cur = [], None
    for c in o.alignments[0]:
        if c.type == "equal":
            if cur:
                out.append(cur); cur = None
            continue
        if cur is None:
            cur = [[], [], 0, 0, 0]
        cur[0] += ref[c.ref_start_idx:c.ref_end_idx]
        cur[1] += hyp[c.hyp_start_idx:c.hyp_end_idx]
        n_r, n_h = c.ref_end_idx - c.ref_start_idx, c.hyp_end_idx - c.hyp_start_idx
        if c.type == "substitute":
            cur[2] += n_r
        elif c.type == "delete":
            cur[3] += n_r
        else:
            cur[4] += n_h
    if cur:
        out.append(cur)
    return [tuple(r) for r in out]


def splits_in_region(ref_w: list[str], hyp_w: list[str]) -> list[tuple[str, list[str]]]:
    """Reference words that appear in the hypothesis as >= 2 consecutive words joining (ZWNJ removed) to them
    (exact matches only, so a lower bound on split words)."""
    found, used = [], set()
    for w in ref_w:
        t = nz(w)
        for i in range(len(hyp_w)):
            if i in used:
                continue
            acc, hit = "", None
            for j in range(i, len(hyp_w)):
                if j in used:
                    break
                acc += nz(hyp_w[j])
                if acc == t:
                    hit = j
                    break
                if not t.startswith(acc):
                    break
            if hit is not None and hit > i:
                found.append((w, hyp_w[i:hit + 1]))
                used.update(range(i, hit + 1))
                break
    return found


def load(run: str, s: str, name: str) -> dict[str, str]:
    return decoding.read_text(catrun.DATA / "exp" / run / "decode" / s / name)


def cmd_splits(runs: list[str], sets: list[str]) -> None:
    res: dict = {"seed": SEED, "runs": {}}
    md = ["# No-LM vs LM: substitutions / deletions / insertions and split-word insertions", ""]
    for run in runs:
        res["runs"][run] = {}
        for s in sets:
            refs = decoding.read_text(catrun.DATA / "prep/fa" / s / "text")
            for dec, fn in (("nolm", "nolm_r2.hyp"), ("lm", "lm_r2_best.hyp")):
                hyps = load(run, s, fn)
                sc = decoding.score(refs, hyps)
                n_split = n_extra = 0
                ex = []
                for u in sorted(refs):
                    r, h = refs[u].split(), hyps.get(u, "").split()
                    sp = [x for reg in regions(r, h) for x in splits_in_region(reg[0], reg[1])]
                    if sp:
                        n_split += len(sp); n_extra += sum(len(p) - 1 for _, p in sp)
                        ex.append({"utt": u, "ref": refs[u], "hyp": hyps.get(u, ""),
                                   "splits": [f"{w} -> {' + '.join(p)}" for w, p in sp]})
                d = {k: sc[k] for k in ("er", "sub", "del", "ins", "n_ref")} | {
                    "hyp_words": sum(len(hyps.get(u, "").split()) for u in refs),
                    "split_words": n_split, "extra_words_from_splits": n_extra,
                    "insertions_explained_by_splits_pct": round(100 * n_extra / max(1, sc["ins"]), 1),
                    "utts_with_splits": len(ex)}
                if dec == "nolm":
                    d["examples"] = random.Random(SEED).sample(ex, min(10, len(ex)))
                res["runs"][run][f"{s}/{dec}"] = d
                print(run, s, dec, {k: v for k, v in d.items() if k != "examples"}, flush=True)
        md += [f"## {run}", "", "| set/decoding | WER | sub | del | ins | ref words | hyp words | split words | "
               "extra words from splits | % of insertions |", "|---|---|---|---|---|---|---|---|---|---|"]
        for k, d in res["runs"][run].items():
            md.append(f"| {k} | {d['er']} | {d['sub']} | {d['del']} | {d['ins']} | {d['n_ref']} | {d['hyp_words']} | "
                      f"{d['split_words']} | {d['extra_words_from_splits']} | {d['insertions_explained_by_splits_pct']} |")
        md.append("")
        for k, d in res["runs"][run].items():
            if "examples" in d:
                md += [f"### {run} {k}: 10 example utterances with split words (random, seed {SEED})", ""]
                for e in d["examples"]:
                    md += [f"- `{e['utt']}`", f"  - REF: {e['ref']}", f"  - HYP: {e['hyp']}",
                           f"  - splits: {'; '.join(e['splits'])}"]
                md.append("")
    name = "splits_" + "_".join(r.split("_")[1] for r in runs)
    (OUT / f"analysis_{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / f"analysis_{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", OUT / f"analysis_{name}.md")


def cmd_compare(runs: list[str], s: str) -> None:
    D = catrun.DATA
    vocab = {l.split()[0] for l in (D / "lm/fa_clean/word_list_r2").read_text(encoding="utf-8").splitlines() if l.strip()}
    lex = dict(l.split("\t", 1) for l in (D / "lexicon/lvow/lexicon_all.txt").read_text(encoding="utf-8").splitlines() if l.strip())
    refs = decoding.read_text(D / "prep/fa" / s / "text")
    cats = ["segmentation", "oov", "homophone", "colloquial", "other"]
    res: dict = {"set": s, "decoding": "lm (lm_r2_best.hyp)", "categories": cats, "colloquial_rules": COLLOQ_RULES, "runs": {}}
    for run in runs:
        hyps = load(run, s, "lm_r2_best.hyp")
        cnt = {c: {"regions": 0, "word_errors": 0} for c in cats}
        pairs = {c: collections.Counter() for c in cats}
        for u in sorted(refs):
            for rw, hw, ns, nd, ni in regions(refs[u].split(), hyps.get(u, "").split()):
                if rw and nz("".join(rw)) == nz("".join(hw)):
                    c = "segmentation"
                elif any(w not in vocab for w in rw):
                    c = "oov"
                elif len(rw) == 1 == len(hw) and rw[0] in lex and hw[0] in lex and lex[rw[0]].split() == lex[hw[0]].split():
                    c = "homophone"
                elif 1 <= len(rw) <= 2 and 1 <= len(hw) <= 2 and rule_maps(" ".join(rw), " ".join(hw)):
                    c = "colloquial"
                else:
                    c = "other"
                cnt[c]["regions"] += 1
                cnt[c]["word_errors"] += ns + nd + ni
                pairs[c][f"{' '.join(rw) or '∅'} -> {' '.join(hw) or '∅'}"] += 1
        sc = decoding.score(refs, hyps)
        res["runs"][run] = {"wer": sc["er"], "sub": sc["sub"], "del": sc["del"], "ins": sc["ins"], "n_ref": sc["n_ref"],
                            "categories": cnt, "top_pairs": {c: pairs[c].most_common(15) for c in cats}}
        assert sum(v["word_errors"] for v in cnt.values()) == sc["sub"] + sc["del"] + sc["ins"], "category sums != S+D+I"
        print(run, s, json.dumps(cnt, ensure_ascii=False), flush=True)
    name = f"compare_{s}_" + "_vs_".join(r.split("_")[1] for r in runs)
    md = [f"# Error categories ({s}, LM decodes): " + " vs ".join(runs), "",
          "First matching category per error region (see scripts/round2/analyze_r2.py).", "",
          "| category | " + " | ".join(f"{r} regions | {r} word errors" for r in runs) + " |",
          "|---|" + "---|---|" * len(runs)]
    for c in cats:
        md.append(f"| {c} | " + " | ".join(f"{res['runs'][r]['categories'][c]['regions']} | "
                                          f"{res['runs'][r]['categories'][c]['word_errors']}" for r in runs) + " |")
    md.append("| total (S+D+I) | " + " | ".join(f"{sum(v['regions'] for v in res['runs'][r]['categories'].values())} | "
                                             f"{res['runs'][r]['sub'] + res['runs'][r]['del'] + res['runs'][r]['ins']}"
                                             for r in runs) + " |")
    for r in runs:
        md += ["", f"## {r}: top pairs per category", ""]
        for c in cats:
            md.append(f"- **{c}**: " + "; ".join(f"{p} ({n})" for p, n in res["runs"][r]["top_pairs"][c][:10]))
    (OUT / f"analysis_{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / f"analysis_{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", OUT / f"analysis_{name}.md")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["splits", "compare"])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--set", default="test")
    ap.add_argument("--sets", nargs="+", default=["dev", "test"])
    a = ap.parse_args()
    cmd_splits(a.runs, a.sets) if a.cmd == "splits" else cmd_compare(a.runs, a.set)


if __name__ == "__main__":
    main()
