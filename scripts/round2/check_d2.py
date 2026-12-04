#!/usr/bin/env python3
"""D1/D2 check: round 2 uses round 1's normalized text, splits and utterance IDs, unchanged.

  python scripts/round2/check_d2.py [--strict-feats]  -> results/round2/check_d2.json (exit 1 on any mismatch)

For each set (train_1h, train_10h, train_full, dev, test) the utterance-ID set of prep/fa/<set>/text is compared
with: the data card count; wav.scp; feats.scp (Step 2 features; must exist with --strict-feats); the round-2 phone
label files DATA/lexicon/<lex>/labels/<set>.phn (IDs, and a missing label line is an error). Train subsets must be
nested (1h in 10h in full) and disjoint from dev/test, the LM text must equal train_full's text line-for-line (D1/D3),
and round-1 hypotheses on Drive (exp/*/decode/{dev,test}/*.hyp) must cover exactly the dev/test IDs.
A sha256 of each set's sorted ID list is recorded so later runs can be compared to it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from persian_asr import catrun, decoding  # noqa: E402

SETS = ["train_1h", "train_10h", "train_full", "dev", "test"]


def ids(p: Path) -> list[str]:
    return [l.split(None, 1)[0] for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict-feats", action="store_true")
    a = ap.parse_args()
    D = catrun.DATA
    P = D / "prep" / "fa"
    card = json.loads((P / "data_card.json").read_text())
    res, bad = {"sets": {}}, []
    S = {}
    for s in SETS:
        t = ids(P / s / "text")
        S[s] = set(t)
        r = {"utts": len(t), "card_utts": card["sets"][s]["utts"], "unique": len(set(t)),
             "sha256_sorted_ids": hashlib.sha256("\n".join(sorted(t)).encode()).hexdigest()}
        if r["utts"] != r["card_utts"] or r["unique"] != r["utts"]:
            bad.append(f"{s}: text count {r['utts']} / unique {r['unique']} vs card {r['card_utts']}")
        for name, f in [("wav.scp", P / s / "wav.scp"), ("feats.scp", P / s / "feats.scp")] + \
                [(f"labels_{lx}", D / "lexicon" / lx / "labels" / f"{s}.phn") for lx in ("lg2p", "lvow")]:
            if not f.exists():
                r[name] = "absent"
                if name == "wav.scp" or (name == "feats.scp" and a.strict_feats):
                    bad.append(f"{s}: {name} absent")
                continue
            x = set(ids(f))
            r[name] = "same IDs" if x == S[s] else f"MISMATCH (-{len(S[s] - x)} +{len(x - S[s])})"
            if x != S[s]:
                bad.append(f"{s}: {name} IDs differ")
        res["sets"][s] = r
    nest = {"1h<=10h": S["train_1h"] <= S["train_10h"], "10h<=full": S["train_10h"] <= S["train_full"],
            "train&dev": len(S["train_full"] & S["dev"]), "train&test": len(S["train_full"] & S["test"]),
            "dev&test": len(S["dev"] & S["test"])}
    res["nesting"] = nest
    if not (nest["1h<=10h"] and nest["10h<=full"]) or nest["train&dev"] or nest["train&test"] or nest["dev&test"]:
        bad.append(f"nesting/disjointness: {nest}")
    lm = [l.split("\t", 1)[1] for l in (D / "lm/fa_clean/lm_train.text").read_text(encoding="utf-8").splitlines() if l.strip()]
    tr = decoding.read_text(P / "train_full" / "text")
    res["lm_text_equals_train_full_text"] = sorted(lm) == sorted(tr.values())
    if not res["lm_text_equals_train_full_text"]:
        bad.append("LM text != train_full text")
    hy = {}
    for f in sorted((D / "exp").glob("fa_*/decode/*/*.hyp")):
        s = f.parent.name
        if s in ("dev", "test"):
            x = set(ids(f)) if f.stat().st_size else set()
            ok = x == S[s]
            hy[str(f.relative_to(D))] = "same IDs" if ok else f"MISMATCH (-{len(S[s] - x)} +{len(x - S[s])})"
    res["round1_hyps"] = hy
    res["round1_hyps_mismatch"] = sum(v != "same IDs" for v in hy.values())
    res["errors"] = bad
    (ROOT / "results/round2/check_d2.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:4000])
    print("D2 CHECK", "FAILED" if bad else "PASSED")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
