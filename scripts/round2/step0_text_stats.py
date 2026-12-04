#!/usr/bin/env python3
"""Step 0 (round 2): ZWNJ / spelling-variant measurements on the round-1 normalized text, and the D6
canonicalizer measurement (vocab size and dev OOV; measurement only, nothing is trained on it).

  python scripts/round2/step0_text_stats.py [--data ~/persian_asr_data] [--out results/round2]

Inputs (round 1, unchanged): prep/fa/train_full/text (training pool, 78,005 utts), prep/fa/{dev,test}/text,
lm/fa_clean/lm_train.text (LM text) and lm/fa_clean/word_list (LM vocabulary).

Definitions (fixed before looking at the numbers):
- ZWNJ token: a whitespace token containing U+200C.
- Spelling-variant group: anchored on every ZWNJ token type w in the training text. With parts p1..pk = w.split(ZWNJ):
    zwnj form   = any token whose ZWNJ-free string equals p1+...+pk and that contains ZWNJ (all placements pooled),
    joined form = the token p1+...+pk,
    space form  = the token n-gram "p1 ... pk" (split exactly where w has ZWNJ).
  A group "has variants" if at least 2 of the 3 spelling types occur. Groups with no ZWNJ form at all
  (space vs joined only) are NOT counted, since a split there cannot be told apart from two real words
  (e.g. "ما در" vs "مادر").
- Tokens affected: running tokens covered by occurrences of any form of a group with variants
  (a space-form occurrence covers k tokens) / all running tokens.
D6 light canonicalizer (measurement only):
  1. standalone "می"/"نمی" followed by a token -> joined with ZWNJ ("می روم" -> "می‌روم");
  2. a token followed by standalone "ها"/"های" -> joined with ZWNJ ("کتاب ها" -> "کتاب‌ها");
  3. joined "میX"/"نمیX"/"Xها"/"Xهای" -> ZWNJ form, ONLY if that ZWNJ form occurs in the training text
     (lexical evidence; avoids rewriting words like "میز" or "تنها").
  Applied to LM text and dev; vocabulary and dev OOV (round-1 definition: running dev tokens not in the
  LM-text vocabulary) reported before and after.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path

ZWNJ = "‌"


def read_text(p: Path) -> dict[str, str]:
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        u, _, t = line.partition("\t")
        out[u] = t.strip()
    return out


def zwnj_stats(lines: list[str]) -> dict:
    toks = [w for t in lines for w in t.split()]
    zt = [w for w in toks if ZWNJ in w]
    chars = sum(len(t.replace(" ", "")) for t in lines)
    return {
        "utterances": len(lines),
        "utterances_with_zwnj": sum(ZWNJ in t for t in lines),
        "utterances_with_zwnj_pct": round(100 * sum(ZWNJ in t for t in lines) / len(lines), 2),
        "tokens": len(toks),
        "tokens_with_zwnj": len(zt),
        "tokens_with_zwnj_pct": round(100 * len(zt) / len(toks), 2),
        "zwnj_chars": sum(t.count(ZWNJ) for t in lines),
        "zwnj_per_1000_nonspace_chars": round(1000 * sum(t.count(ZWNJ) for t in lines) / chars, 2),
        "types": len(set(toks)),
        "types_with_zwnj": len(set(zt)),
        "types_with_zwnj_pct": round(100 * len(set(zt)) / len(set(toks)), 2),
    }


def variant_groups(lines: list[str]) -> tuple[list[dict], dict]:
    sents = [t.split() for t in lines]
    uni = collections.Counter(w for s in sents for w in s)
    keyed = collections.defaultdict(list)          # zwnj-free key -> ZWNJ token types
    for w in uni:
        if ZWNJ in w:
            keyed[w.replace(ZWNJ, "")].append(w)
    # space forms: the split of each ZWNJ type at its ZWNJ positions (one or more anchors per key)
    splits = collections.defaultdict(set)          # key -> set of part tuples
    for k, ws in keyed.items():
        for w in ws:
            parts = tuple(p for p in w.split(ZWNJ) if p)
            if len(parts) >= 2:
                splits[k].add(parts)
    by_len = collections.defaultdict(dict)        # n -> {parts tuple: key}
    for k, ps in splits.items():
        for p in ps:
            by_len[len(p)][p] = k
    ngram = collections.Counter()                  # (key, parts) -> count
    for s in sents:
        for n, table in by_len.items():
            for i in range(len(s) - n + 1):
                tup = tuple(s[i:i + n])
                if tup in table:
                    ngram[(table[tup], tup)] += 1
    groups = []
    for k, ws in keyed.items():
        z = sum(uni[w] for w in ws)
        j = uni.get(k, 0)
        sp_forms = {" ".join(p): ngram[(k, p)] for p in splits.get(k, ()) if ngram[(k, p)]}
        sp = sum(sp_forms.values())
        types = sum(x > 0 for x in (z, j, sp))
        groups.append({
            "key": k, "zwnj_forms": {w: uni[w] for w in sorted(ws, key=lambda w: -uni[w])},
            "zwnj": z, "joined": j, "space": sp, "space_forms": sp_forms,
            "n_spelling_types": types, "total": z + j + sp,
            "tokens_covered": z + j + sum(c * len(f.split()) for f, c in sp_forms.items()),
        })
    n_tok = sum(uni.values())
    var = [g for g in groups if g["n_spelling_types"] >= 2]
    summary = {
        "zwnj_word_groups": len(groups),
        "groups_with_2plus_spellings": len(var),
        "groups_with_3_spellings": sum(g["n_spelling_types"] == 3 for g in groups),
        "groups_zwnj_and_joined": sum(g["zwnj"] > 0 and g["joined"] > 0 for g in var),
        "groups_zwnj_and_space": sum(g["zwnj"] > 0 and g["space"] > 0 for g in var),
        "groups_joined_and_space_only": sum(g["zwnj"] == 0 for g in var),
        "running_tokens": n_tok,
        "tokens_in_variant_groups": sum(g["tokens_covered"] for g in var),
        "tokens_in_variant_groups_pct": round(100 * sum(g["tokens_covered"] for g in var) / n_tok, 2),
    }
    # tokens written in a spelling other than the group's most frequent spelling type
    minor = 0
    for g in var:
        cnt = {"zwnj": g["zwnj"], "joined": g["joined"], "space": g["space"]}
        top = max(cnt, key=cnt.get)
        for t, c in cnt.items():
            if t != top:
                minor += c  # occurrences of the word (a space-form n-gram counts once)
    summary["word_occurrences_in_non_majority_spelling"] = minor
    var.sort(key=lambda g: -g["total"])
    return var, summary


# ---- D6 light canonicalizer ------------------------------------------------------------------
PREFIXES = ("نمی", "می")
SUFFIXES = ("های", "ها")


def canonicalizer(train_vocab: set[str]):
    def canon_tokens(toks: list[str]) -> list[str]:
        out: list[str] = []
        i = 0
        while i < len(toks):
            w = toks[i]
            if w in PREFIXES and i + 1 < len(toks):          # rule 1
                w = w + ZWNJ + toks[i + 1]
                i += 1
            while i + 1 < len(toks) and toks[i + 1] in SUFFIXES:  # rule 2
                w = w + ZWNJ + toks[i + 1]
                i += 1
            if ZWNJ not in w:                                  # rule 3 (evidence-gated)
                for p in PREFIXES:
                    if w.startswith(p) and len(w) > len(p) and (p + ZWNJ + w[len(p):]) in train_vocab:
                        w = p + ZWNJ + w[len(p):]
                        break
                for s in SUFFIXES:
                    if w.endswith(s) and len(w) > len(s) and (w[:-len(s)] + ZWNJ + s) in train_vocab:
                        w = w[:-len(s)] + ZWNJ + s
                        break
            out.append(w)
            i += 1
        return out
    return lambda t: " ".join(canon_tokens(t.split()))


def oov(lm_lines: list[str], ev: list[str]) -> dict:
    vocab = {w for t in lm_lines for w in t.split()}
    words = [w for t in ev for w in t.split()]
    n = sum(w not in vocab for w in words)
    return {"vocab": len(vocab), "eval_tokens": len(words), "oov_tokens": n, "oov_pct": round(100 * n / len(words), 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("PERSIAN_ASR_DATA", str(Path.home() / "persian_asr_data")))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "results" / "round2"))
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train = list(read_text(data / "prep/fa/train_full/text").values())
    dev = list(read_text(data / "prep/fa/dev/text").values())
    test = list(read_text(data / "prep/fa/test/text").values())
    lm_lines = list(read_text(data / "lm/fa_clean/lm_train.text").values())   # "lm0000000<TAB>text" lines
    res = {"inputs": {"train_full_utts": len(train), "dev_utts": len(dev), "test_utts": len(test), "lm_lines": len(lm_lines)}}
    res["zwnj_train"] = zwnj_stats(train)
    res["zwnj_dev"] = zwnj_stats(dev)
    res["zwnj_test"] = zwnj_stats(test)
    var, summ = variant_groups(train)
    res["variants_train"] = summ
    res["variants_train_top30"] = var[:30]
    dvar, dsumm = variant_groups(dev)
    res["variants_dev"] = dsumm
    # D6
    train_vocab = {w for t in train for w in t.split()}
    canon = canonicalizer(train_vocab)
    lm_c = [canon(t) for t in lm_lines]
    dev_c = [canon(t) for t in dev]
    test_c = [canon(t) for t in test]
    res["d6"] = {
        "rules": "see module docstring",
        "before": {"dev": oov(lm_lines, dev), "test": oov(lm_lines, test)},
        "after": {"dev": oov(lm_c, dev_c), "test": oov(lm_c, test_c)},
        "lm_lines_changed": sum(a != b for a, b in zip(lm_lines, lm_c)),
        "dev_lines_changed": sum(a != b for a, b in zip(dev, dev_c)),
        "lm_tokens_changed_examples": [],
    }
    ex = collections.Counter()
    for a_, b_ in zip(lm_lines, lm_c):
        if a_ != b_:
            for w in b_.split():
                if ZWNJ in w and w not in a_.split():
                    ex[w] += 1
    res["d6"]["lm_tokens_changed_examples"] = ex.most_common(20)
    (out / "step0_text_stats.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    # short markdown
    z = res["zwnj_train"]
    md = ["# Step 0 text measurements (training pool = train_full, round-1 normalized text)", "",
          f"- ZWNJ: {z['tokens_with_zwnj']:,} of {z['tokens']:,} tokens ({z['tokens_with_zwnj_pct']}%), "
          f"{z['types_with_zwnj']:,} of {z['types']:,} types ({z['types_with_zwnj_pct']}%), "
          f"{z['utterances_with_zwnj_pct']}% of utterances.",
          f"- Variant groups (ZWNJ-anchored, >= 2 of zwnj/joined/space): {summ['groups_with_2plus_spellings']:,} "
          f"(3 spellings: {summ['groups_with_3_spellings']:,}); tokens covered {summ['tokens_in_variant_groups']:,} "
          f"= {summ['tokens_in_variant_groups_pct']}% of {summ['running_tokens']:,}; word occurrences not in the "
          f"group's majority spelling: {summ['word_occurrences_in_non_majority_spelling']:,}.",
          "", "| # | key (ZWNJ removed) | zwnj | joined | space | total |", "|---|---|---|---|---|---|"]
    for i, g in enumerate(var[:30], 1):
        zf = next(iter(g["zwnj_forms"]))
        md.append(f"| {i} | <bdi>{zf}</bdi> | {g['zwnj']} | {g['joined']} | {g['space']} | {g['total']} |")
    d = res["d6"]
    md += ["", "## D6 light canonicalizer (measurement only)", "",
           "| | LM vocab | dev OOV % | test OOV % |", "|---|---|---|---|",
           f"| round-1 text | {d['before']['dev']['vocab']:,} | {d['before']['dev']['oov_pct']} | {d['before']['test']['oov_pct']} |",
           f"| canonicalized | {d['after']['dev']['vocab']:,} | {d['after']['dev']['oov_pct']} | {d['after']['test']['oov_pct']} |",
           "", f"LM lines changed: {d['lm_lines_changed']:,}; dev lines changed: {d['dev_lines_changed']:,}."]
    (out / "step0_text_stats.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
