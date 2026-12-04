#!/usr/bin/env python3
"""Step 3 (D5 survey): coverage of the 21,052-word LM vocabulary by candidate vowelized Persian dictionaries.
Downloads each candidate into its own directory under /content/lvow_src (data only, never executed) and reports
type/token coverage after the round-1 normalizer is applied to the dictionary headwords (same as our text), with
and without ZWNJ in the lookup key.

  python scripts/round2/lvow_coverage.py  -> results/round2/lvow_coverage.json
"""
from __future__ import annotations

import ast
import collections
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from persian_asr import decoding  # noqa: E402
from persian_asr.normalize_fa import normalize  # noqa: E402

ZWNJ = "‌"
SRC = Path("/content/lvow_src")
CANDIDATES = {
    "wikipron_fas_broad": ("https://github.com/CUNY-CL/wikipron/raw/refs/heads/master/data/scrape/tsv/fas_arab_broad.tsv",
                           "Wiktionary via WikiPron (CC BY-SA; tool Apache-2.0)"),
    "wikipron_fas_narrow": ("https://github.com/CUNY-CL/wikipron/raw/refs/heads/master/data/scrape/tsv/fas_arab_narrow.tsv",
                            "Wiktionary via WikiPron (CC BY-SA; tool Apache-2.0)"),
    "kaameldict": ("https://huggingface.co/datasets/MahtaFetrat/KaamelDict/resolve/main/KaamelDict.csv", "GPL"),
    "persiang2p_tihu_big": ("https://raw.githubusercontent.com/PasaOpasen/PersianG2P/master/PersianG2p/data/tihudictBIG.json",
                            "code MIT; data from Tihu-dict (GPL-3)"),
}


def fetch(name: str, url: str) -> Path:
    d = SRC / name
    d.mkdir(parents=True, exist_ok=True)
    f = d / url.rsplit("/", 1)[-1]
    if not f.exists():
        subprocess.run(["curl", "-sfL", "-o", str(f), url], check=True)
    return f


def load(name: str, f: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = collections.defaultdict(list)
    if name.startswith("wikipron"):
        for line in f.read_text(encoding="utf-8").splitlines():
            w, _, p = line.partition("\t")
            if p:
                out[w].append(p)
    elif name == "kaameldict":
        with f.open(encoding="utf-8") as fo:
            for r in csv.DictReader(fo):
                try:
                    prons = ast.literal_eval(r["phoneme"])
                except Exception:
                    prons = [r["phoneme"]]
                for p in prons:
                    out[r["grapheme"]].append(" ".join(p) if isinstance(p, (list, tuple)) else str(p))
    elif name == "persiang2p_tihu_big":
        d = json.loads(f.read_text(encoding="utf-8"))
        for w, p in d.items():
            out[w].append(p if isinstance(p, str) else " ".join(p))
    return out


def main() -> None:
    data = Path(os.environ.get("PERSIAN_ASR_DATA", str(Path.home() / "persian_asr_data")))
    vocab = [l.split()[0] for l in (data / "lm/fa_clean/word_list").read_text(encoding="utf-8").splitlines() if l.strip()]
    cnt = collections.Counter(w for t in decoding.read_text(data / "lm/fa_clean/lm_train.text").values() for w in t.split())
    dev = collections.Counter(w for t in decoding.read_text(data / "prep/fa/dev/text").values() for w in t.split())
    res = {"vocab": len(vocab), "lm_tokens": sum(cnt.values())}
    for name, (url, lic) in CANDIDATES.items():
        try:
            f = fetch(name, url)
            raw = load(name, f)
        except Exception as e:
            res[name] = {"error": repr(e)[:300], "licence": lic}
            continue
        keyed: dict[str, list[str]] = collections.defaultdict(list)
        keyed_nz: dict[str, list[str]] = collections.defaultdict(list)
        for w, ps in raw.items():
            nw = normalize(w)
            if not nw or " " in nw:
                continue
            keyed[nw] += ps
            keyed_nz[nw.replace(ZWNJ, "")] += ps
        cov = [w for w in vocab if w in keyed]
        cov_nz = [w for w in vocab if w in keyed or w.replace(ZWNJ, "") in keyed_nz]
        dev_in = [w for w in dev if w in set(vocab)]
        res[name] = {
            "licence": lic, "url": url, "bytes": f.stat().st_size, "headwords": len(raw),
            "headwords_single_token_after_norm": len(keyed),
            "vocab_types_covered": len(cov), "vocab_types_covered_pct": round(100 * len(cov) / len(vocab), 2),
            "vocab_types_covered_zwnj_insensitive": len(cov_nz),
            "vocab_types_covered_zwnj_insensitive_pct": round(100 * len(cov_nz) / len(vocab), 2),
            "lm_tokens_covered_pct": round(100 * sum(cnt[w] for w in cov_nz) / sum(cnt.values()), 2),
            "dev_invocab_tokens_covered_pct": round(100 * sum(dev[w] for w in dev_in if w in set(cov_nz)) /
                                                    max(1, sum(dev[w] for w in dev_in)), 2),
            "multi_pron_headwords_pct": round(100 * sum(len(set(v)) > 1 for v in keyed.values()) / max(1, len(keyed)), 2),
            "examples": {w: keyed.get(w, keyed_nz.get(w.replace(ZWNJ, ""), []))[:2]
                         for w in ["را", "به", "است", "می‌کند", "کتاب", "خانه", "دوست", "خیلی"]},
            "symbols": sorted({s for v in keyed.values() for p in v for s in p.split()})[:120],
        }
    out = ROOT / "results/round2/lvow_coverage.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in res.items():
        if isinstance(v, dict):
            print(k, {kk: v.get(kk) for kk in ("licence", "headwords", "vocab_types_covered_pct",
                                              "vocab_types_covered_zwnj_insensitive_pct", "lm_tokens_covered_pct",
                                              "dev_invocab_tokens_covered_pct", "multi_pron_headwords_pct", "error")})
            print("   examples:", v.get("examples"))
            print("   symbols:", " ".join(v.get("symbols", [])))


if __name__ == "__main__":
    main()
