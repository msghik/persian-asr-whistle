#!/usr/bin/env python3
"""Step 3: build the two pronunciation lexicons (L-G2P, L-vow) for every LM-vocabulary and dev/test word.

  python scripts/round2/build_lexicons.py [--byt5-batch 64]   (Colab CPU; ~30-60 min, mostly the ByT5 G2P)

Outputs (DATA/lexicon/, on Drive only -- L-vow derives from GPL data, see PROGRESS.md D5 decision):
  lexicon/<name>/lexicon_lm.txt    LM-vocabulary words that have a pronunciation ("word<TAB>p1 p2 ..."), used for
                                   the CAT LexiconTokenizer (training labels + decoding graph)
  lexicon/<name>/lexicon_all.txt   + dev/test words (for the phoneme references used by PER)
  lexicon/<name>/phones.txt        phone inventory with counts over lexicon_lm (type-weighted)
  lexicon/<name>/source.tsv        (L-vow) word, source (dict/dict_joined/g2p), choice notes
  lexicon/dropped_words.txt        words with no pronunciation in either lexicon (dropped from lexicon and LM, D4)
  results/round2/lexicons_report.json  counts (no word lists from the GPL data)

Rules (D4/D5, PROGRESS.md):
- G2P key = word with ZWNJ and Unicode bidi controls removed (joined input; step 0 found joined input not worse).
- A word is pronounceable iff its key consists of Persian/Arabic letters only; otherwise (Latin, empty) it is
  dropped from BOTH lexicons, so both cover the same words. Digit tokens: none occur (step 3 exploration), so
  Prof. Ou's number table is not needed; the script fails if a digit token appears.
- L-G2P: LanguageNet persian_2_2_2.fst 1-best + Prof. Ou's section-3 corrections (persian_asr.lexicon).
- L-vow: KaamelDict (normalized headword; exact form first, then the ZWNJ-free form); pronunciation = the
  highest `prob` when probs are given for every pronunciation, else the first listed; words not in KaamelDict ->
  persian-byt5-g2p (HF AminMadani/persian-byt5-g2p @ a43b2305, beam 2, no input truncation) on the key.
  KaamelDict/ByT5 symbols are mapped onto our phone set with KAAMEL_MAP (documented in PROGRESS.md).
"""
from __future__ import annotations

import argparse
import ast
import collections
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from persian_asr import decoding, lexicon  # noqa: E402
from persian_asr.normalize_fa import normalize  # noqa: E402

ZWNJ = "‌"
BIDI = re.compile("[‎‏‪-‮⁦-⁩]")
PERSIAN_ONLY = re.compile(r"[ء-غف-يپچژکگیآأؤئۀ]+")
T = Path("/root/persian_asr_local/tools")
KAAMEL_CSV = Path("/content/lvow_src/kaameldict/KaamelDict.csv")
BYT5_ID, BYT5_REV = "AminMadani/persian-byt5-g2p", "a43b2305f3c167df949c558a9ac969a3d8c64a55"
# KaamelDict / persian-byt5-g2p symbols (KaamelDict card) -> our phone symbols (Prof. Ou's conventions:
# pʰ for p, ɡ (U+0261), r, ɣ for both غ/ق). Affricates are single phones written with the IPA tie bar, t͡ʃ and d͡ʒ
# (U+0361), the exact spelling of Whistle-small's units (results/round2/whistle_small_units.txt:42,50), so that
# P1 inherits those rows: tʃ/t͡ʃ are the same IPA phone, only the notation differs.
KAAMEL_MAP = {"A": "ɒ", "a": "æ", "e": "e", "o": "o", "i": "i", "u": "u", "y": "j", "j": "d͡ʒ", "C": "t͡ʃ", "S": "ʃ",
              "Z": "ʒ", "q": "ɣ", "?": "ʔ", "x": "x", "g": "ɡ", "p": "pʰ", "r": "r", "b": "b", "d": "d", "f": "f",
              "h": "h", "k": "k", "l": "l", "m": "m", "n": "n", "s": "s", "t": "t", "v": "v", "z": "z"}


def g2p_key(w: str) -> str:
    return BIDI.sub("", w).replace(ZWNJ, "")


SPACE_IN_PRON = [0]


def map_kaamel(symbols: list[str]) -> str:
    # A few KaamelDict pronunciations of one-token (ZWNJ-joined) headwords contain " " between their parts
    # (e.g. ? a z i y a t ' ' v a ' ' ? A z A r); the space is dropped and counted.
    if " " in symbols:
        SPACE_IN_PRON[0] += 1
        symbols = [s for s in symbols if s != " "]
    bad = [s for s in symbols if s not in KAAMEL_MAP]
    if bad:
        raise ValueError(f"unmapped KaamelDict symbols {bad} in {symbols}")
    return " ".join(KAAMEL_MAP[s] for s in symbols)


EMPTY_ROWS: list[str] = []


def load_kaamel() -> tuple[dict, dict]:
    exact: dict[str, tuple[list[str], str]] = {}
    joined: dict[str, tuple[list[str], str]] = {}
    with KAAMEL_CSV.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            prons = [list(p) for p in ast.literal_eval(r["phoneme"]) if len(p)]
            if not prons:
                EMPTY_ROWS.append(r["grapheme"])
                continue
            probs = ast.literal_eval(r["prob"]) if r["prob"].strip() else []
            note = ""
            if len(prons) > 1 and len(probs) == len(prons):
                best = max(range(len(probs)), key=lambda i: (probs[i], -i))
                note = "prob" + ("_tie" if sorted(probs)[-1] == sorted(probs)[-2] else "")
            else:
                best = 0
                note = "first_of_%d" % len(prons) if len(prons) > 1 else ""
            h = normalize(r["grapheme"])
            if not h or " " in h:
                continue
            exact.setdefault(h, (prons[best], note))
            joined.setdefault(g2p_key(h), (prons[best], note))
    return exact, joined


def byt5_batch(words: list[str], batch: int) -> dict[str, str]:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    torch.set_num_threads(os.cpu_count() or 4)
    tok = AutoTokenizer.from_pretrained(BYT5_ID, revision=BYT5_REV)
    model = AutoModelForSeq2SeqLM.from_pretrained(BYT5_ID, revision=BYT5_REV).eval()
    out: dict[str, str] = {}
    t0 = time.time()
    for i in range(0, len(words), batch):
        chunk = words[i:i + batch]
        enc = tok(chunk, return_tensors="pt", padding=True)          # no truncation (the repo's helper cuts at 64 bytes)
        with torch.inference_mode():
            gen = model.generate(**enc, max_length=128, num_beams=2, early_stopping=True)
        for w, g in zip(chunk, tok.batch_decode(gen, skip_special_tokens=True)):
            out[w] = g.strip()
        if (i // batch) % 20 == 0:
            print(f"[byt5] {i + len(chunk)}/{len(words)} words, {time.time() - t0:.0f} s", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--byt5-batch", type=int, default=64)
    ap.add_argument("--data", default=os.environ.get("PERSIAN_ASR_DATA", str(Path.home() / "persian_asr_data")))
    a = ap.parse_args()
    data = Path(a.data)
    out_root = data / "lexicon"
    vocab = [l.split()[0] for l in (data / "lm/fa_clean/word_list").read_text(encoding="utf-8").splitlines() if l.strip()]
    ev = sorted({w for s in ("dev", "test") for t in decoding.read_text(data / f"prep/fa/{s}/text").values() for w in t.split()})
    words = sorted(set(vocab) | set(ev))
    assert not any(re.search(r"[0-9۰-۹٠-٩]", w) for w in words), "digit token found: add Ou's number table"
    keys = {w: g2p_key(w) for w in words}
    pron_ok = {w for w in words if PERSIAN_ONLY.fullmatch(keys[w] or "x")}
    dropped = sorted(set(words) - pron_ok)
    rep: dict = {"words": len(words), "lm_vocab": len(vocab), "dev_test_types": len(ev),
                 "dropped_no_pronunciation": len(dropped), "dropped_in_lm_vocab": sum(w in set(vocab) for w in dropped),
                 "keys_with_bidi_controls": sum(bool(BIDI.search(w)) for w in words)}

    # ---- L-G2P --------------------------------------------------------------------------------------------
    uk = sorted({keys[w] for w in pron_ok})
    g = lexicon.phonetisaurus_batch(T / "phonetisaurus/bin/phonetisaurus-g2pfst", T / "g2ps/models/persian_2_2_2.fst", uk)
    lg2p = {}
    for w in sorted(pron_ok):
        raw = g.get(keys[w], [(None, "")])[0][1]
        p = lexicon.l_g2p_pron(keys[w], raw) if raw.strip() else ""
        if p:
            lg2p[w] = p
    rep["lg2p_empty_g2p_output"] = len(pron_ok) - len(lg2p)
    rep["ou_word_fixes_applied"] = sorted(k for k in lexicon.OU_WORD_FIXES if any(keys[w] == k for w in pron_ok))

    # ---- L-vow --------------------------------------------------------------------------------------------
    exact, joined = load_kaamel()
    rep["kaameldict_rows_without_pronunciation"] = len(EMPTY_ROWS)
    lvow, src = {}, {}
    need_g2p = []
    for w in sorted(pron_ok):
        bw = BIDI.sub("", w)
        if bw in exact:
            p, note = exact[bw]; lvow[w] = map_kaamel(p); src[w] = ("dict", note)
        elif keys[w] in joined:
            p, note = joined[keys[w]]; lvow[w] = map_kaamel(p); src[w] = ("dict_joined", note)
        else:
            need_g2p.append(w)
    gk = sorted({keys[w] for w in need_g2p})
    rep["lvow_byt5_inputs"] = len(gk)
    pred = byt5_batch(gk, a.byt5_batch) if gk else {}
    bad_g2p = 0
    for w in need_g2p:
        s = pred.get(keys[w], "").split()
        try:
            lvow[w] = map_kaamel(s) if s else ""
            src[w] = ("g2p", "")
        except ValueError:
            bad_g2p += 1
            lvow[w] = ""; src[w] = ("g2p_unmappable", " ".join(s))
        if not lvow[w]:
            del lvow[w]
    rep["lvow_byt5_unmappable_or_empty"] = len(need_g2p) - sum(w in lvow for w in need_g2p)

    # both lexicons must cover the same words: a word lacking a pron in either is dropped from both
    both = sorted(set(lg2p) & set(lvow))
    extra_drop = sorted(pron_ok - set(both))
    rep["dropped_missing_in_one_lexicon"] = len(extra_drop)
    dropped = sorted(set(dropped) | set(extra_drop))
    vs = set(vocab)
    for name, lex in (("lg2p", lg2p), ("lvow", lvow)):
        d = out_root / name
        d.mkdir(parents=True, exist_ok=True)
        lm_words = [w for w in both if w in vs]
        (d / "lexicon_lm.txt").write_text("".join(f"{w}\t{lex[w]}\n" for w in lm_words), encoding="utf-8")
        (d / "lexicon_all.txt").write_text("".join(f"{w}\t{lex[w]}\n" for w in both), encoding="utf-8")
        ph = collections.Counter(p for w in lm_words for p in lex[w].split())
        (d / "phones.txt").write_text("".join(f"{p}\t{c}\n" for p, c in sorted(ph.items(), key=lambda x: -x[1])),
                                      encoding="utf-8")
        rep[name] = {"lexicon_lm_words": len(lm_words), "lexicon_all_words": len(both), "n_phones": len(ph),
                     "phones": sorted(ph)}
    with (out_root / "lvow" / "source.tsv").open("w", encoding="utf-8") as f:
        f.write("word\tsource\tnote\n")
        for w in both:
            f.write(f"{w}\t{src[w][0]}\t{src[w][1]}\n")
    srcc = collections.Counter(src[w][0] for w in both if w in vs)
    rep["lvow"]["lm_word_sources"] = dict(srcc)
    rep["lvow"]["lm_words_kaamel_prob_tie"] = sum(1 for w in both if w in vs and src[w][1] == "prob_tie")
    rep["lvow"]["lm_words_kaamel_multi_first"] = sum(1 for w in both if w in vs and src[w][1].startswith("first_of"))
    (out_root / "dropped_words.txt").write_text("".join(w + "\n" for w in dropped), encoding="utf-8")
    rep["dropped_total"] = len(dropped)
    rep["kaamel_prons_with_space_dropped"] = SPACE_IN_PRON[0]
    rep["dropped_total_in_lm_vocab"] = sum(w in vs for w in dropped)
    rep["phone_set_union"] = sorted(set(rep["lg2p"]["phones"]) | set(rep["lvow"]["phones"]))
    (ROOT / "results/round2/lexicons_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    main()
