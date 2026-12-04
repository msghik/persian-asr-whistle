#!/usr/bin/env python3
"""Step 3 exploration (no decisions): run persian_2_2_2 (5-best) on every LM-vocabulary and dev/test word and
tally what comes out, so that the lexicon rules are fixed with evidence.
  python scripts/round2/explore_lg2p.py -> results/round2/explore_lg2p.json"""
import collections, json, os, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from persian_asr import decoding, lexicon  # noqa: E402

ZWNJ = "‌"
T = Path("/root/persian_asr_local/tools")
data = Path(os.environ.get("PERSIAN_ASR_DATA", str(Path.home() / "persian_asr_data")))
vocab = [l.split()[0] for l in (data / "lm/fa_clean/word_list").read_text(encoding="utf-8").splitlines() if l.strip()]
ev = collections.Counter(w for s in ("dev", "test") for t in decoding.read_text(data / f"prep/fa/{s}/text").values() for w in t.split())
words = sorted(set(vocab) | set(ev))
latin = [w for w in words if re.search(r"[A-Za-z]", w)]
digit = [w for w in words if re.search(r"[0-9۰-۹]", w)]
other = [w for w in words if not re.fullmatch(r"[؀-ۿ‌]+", w) and w not in latin and w not in digit]
keys = sorted({w.replace(ZWNJ, "") for w in words})
g = lexicon.phonetisaurus_batch(T / "phonetisaurus/bin/phonetisaurus-g2pfst", T / "g2ps/models/persian_2_2_2.fst", keys, nbest=5)
IPA_OK = set("a b d e f h i j k l m n o p q r s t u v x z æ ð ħ ɑ ɒ ɡ ɢ ɣ ɾ ʃ ʒ ʔ ʕ θ g".split()) | {"aː", "eː", "oː", "uː", "ɒː", "tʃ", "dʒ", "sˤ", "tˤ", "dˤ", "ðˤ"}
sym1 = collections.Counter()
nonipa_words, empty, fixed_by_nbest = [], [], 0
for k in keys:
    hyps = [p for _, p in g.get(k, [])]
    if not hyps or not hyps[0].strip():
        empty.append(k); continue
    for s in hyps[0].split():
        sym1[s] += 1
    if any(s not in IPA_OK for s in hyps[0].split()):
        nonipa_words.append((k, hyps[0]))
        if any(all(s in IPA_OK for s in h.split()) and h.strip() for h in hyps[1:]):
            fixed_by_nbest += 1
res = {"words_total": len(words), "lm_vocab": len(vocab), "dev_test_types": len(ev),
       "dev_test_oov_types": len(set(ev) - set(vocab)), "latin_words": len(latin), "latin_examples": latin[:30],
       "digit_words": len(digit), "digit_examples": digit[:30], "other_script_words": len(other), "other_examples": other[:30],
       "g2p_keys": len(keys), "empty_output": len(empty), "empty_examples": empty[:30],
       "top1_symbols": sym1.most_common(), "top1_nonipa_words": len(nonipa_words),
       "top1_nonipa_examples": nonipa_words[:40], "nonipa_fixed_by_nbest": fixed_by_nbest}
(ROOT / "results/round2/explore_lg2p.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if not k.endswith("examples")}, ensure_ascii=False))
print("nonipa examples:", res["top1_nonipa_examples"][:25])
print("latin:", latin[:20], "digit:", digit[:20], "other:", other[:20], "empty:", empty[:20])
