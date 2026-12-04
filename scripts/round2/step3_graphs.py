#!/usr/bin/env python3
"""Step 3 (Colab CPU): tokenizers, decoding graphs and phone labels for the round-2 systems.

  python scripts/round2/step3_graphs.py      (needs build_lexicons.py outputs, Kaldi, the fa_clean LM)
    -> DATA/tok/fa_lex_{lg2p,lvow}.tknz, DATA/tok/fa_{1h,10h}_bpe500_id.tknz      (CAT tokenizers)
    -> DATA/lm/fa_clean/word_list_r2                                             (D4: LM vocabulary minus dropped words)
    -> DATA/lm/fa_flat0/flat0.arpa                                               (the "no LM" G, see below)
    -> DATA/graph/r2/<tokenizer>__{fa_clean,flat0}/TLG.fst                       (CAT build_decoding_graph.sh)
    -> DATA/lexicon/<lex>/labels/<set>.phn  "utt<TAB>p1 p2 ..."  (train_1h/10h/full, dev, test)
    -> results/round2/step3_graphs.json

One LM for all systems (D3): fa_clean's 4-gram ARPA (over word indices of its SimpleTokenizer). D4 drops the words
without a pronunciation from the lexicon AND the LM. CAT's graph builder (prep_decoding_graph_materials.py) puts in
words.txt only the T-tokenizer words that are in G's vocabulary, and arpa2fst --read-symbol-table skips every
n-gram that contains a word missing from words.txt, so for the phoneme graphs the dropped words disappear from G
(the n-grams are counted below). For the S2 rerun's BPE graphs the word list passed to the builder is word_list_r2,
so every round-2 graph has the same 21,000-word vocabulary.

"No LM" decoding (user decision 2026-12-04: phoneme systems get greedy PER + an LM-weight-0 WFST column, also for
the S2 rerun). CAT's cat/ctc/fst_decode.sh passes --acoustic-scale=acwt/lmwt to latgen-faster, so lmwt=0 divides by
zero. The exact equivalent of LM weight 0 is a G in which every word costs 0: flat0.arpa is a unigram ARPA over the
same word indices (word_list_r2 + <unk>) with log10 p = 0 for every word and </s> (<s> = -99 as usual). Decoding the
flat0 graph at lmwt 1 gives LM cost 0 * anything = 0: lexicon- and vocabulary-constrained, LM ignored.
"""
from __future__ import annotations

import collections
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from persian_asr import catrun, decoding  # noqa: E402

DATA = catrun.DATA
LM = DATA / "lm" / "fa_clean"
SETS = ["train_1h", "train_10h", "train_full", "dev", "test"]


def lines(p: Path) -> list[str]:
    return [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def fstinfo(f: Path) -> dict:
    env = decoding.kaldi_env()
    out = subprocess.run(["fstinfo", str(f)], env=env, capture_output=True, text=True, check=True).stdout
    return {k.strip(): int(v) for k, v in (l.rsplit(None, 1) for l in out.splitlines()
                                             if l.startswith(("# of states", "# of arcs")))}


def build(tok: Path, word_list: Path | None, out: Path, arpa: Path) -> dict:
    ws = catrun.ensure_workspace()
    t0 = time.time()
    if not (out / "TLG.fst").exists():
        cmd = ["bash", "utils/tool/build_decoding_graph.sh"]
        if word_list is not None:
            cmd += ["--word_list", str(word_list)]
        cmd += [str(tok), str(LM / "tokenizer_lm.tknz"), str(arpa), str(out)]
        r = subprocess.run(cmd, cwd=ws, env=decoding.kaldi_env(), capture_output=True, text=True)
        (out / "build.log").write_text(r.stdout + "\n" + r.stderr)
        if r.returncode:
            raise RuntimeError(f"graph build failed for {tok}: {r.stderr[-2000:]}")
    lexp = lines(out / "lexiconp.txt")
    rep = {"tokenizer": str(tok), "graph": str(out / "TLG.fst"), "build_s": round(time.time() - t0),
           "lexiconp_entries": len(lexp), "lexiconp_first_line": lexp[0],
           "words_txt": len(lines(out / "words.txt")), "units_txt": len(lines(out / "units.txt")),
           "TLG_bytes": (out / "TLG.fst").stat().st_size, "TLG": fstinfo(out / "TLG.fst")}
    log = (out / "build.log").read_text() if (out / "build.log").exists() else ""
    rep["arpa2fst_warnings"] = [l for l in log.splitlines() if "WARNING" in l][:8]
    # <unk> must be the first lexicon entry and map to the <unk> unit (prep_decoding_graph_materials.py writes
    # lexicon[0] as "<unk>"): otherwise the first real word would be silently renamed to <unk>.
    assert lexp[0].split()[0] == "<unk>" and lexp[0].split()[2:] == ["<unk>"], lexp[0]
    return rep


def arpa_ngrams_with(ids: set[str]) -> dict:
    """Count n-grams of the fa_clean ARPA (word indices) per order, and those containing one of `ids`."""
    tot, hit, order = collections.Counter(), collections.Counter(), 0
    with (LM / "4gram.arpa").open(encoding="utf-8") as f:
        for l in f:
            m = re.match(r"\\(\d)-grams:", l)
            if m:
                order = int(m.group(1)); continue
            if not order or not l.strip() or l.startswith("\\"):
                continue
            ws = l.split("\t")[1].split() if "\t" in l else l.split()[1:order + 1]
            tot[order] += 1
            if ids.intersection(ws):
                hit[order] += 1
    return {"ngrams": dict(tot), "ngrams_with_dropped_words": dict(hit)}


def main() -> None:
    from cat.shared import tokenizer as tknz
    res: dict = {"date": time.strftime("%F %T")}
    dropped = set(lines(DATA / "lexicon" / "dropped_words.txt"))
    vocab = [l.split()[0] for l in lines(LM / "word_list")]
    keep = [w for w in vocab if w not in dropped]
    lex_lm = {name: {l.split("\t")[0] for l in lines(DATA / "lexicon" / name / "lexicon_lm.txt")} for name in ("lg2p", "lvow")}
    assert lex_lm["lg2p"] == lex_lm["lvow"] == set(keep), "lexicon_lm words != LM vocabulary minus dropped words"
    wl = LM / "word_list_r2"
    wl.write_text("".join(w + "\n" for w in keep), encoding="utf-8")
    res["vocab"] = {"lm_word_list": len(vocab), "dropped_in_lm_vocab": len(vocab) - len(keep), "word_list_r2": len(keep)}

    gt = tknz.load(str(LM / "tokenizer_lm.tknz"))
    g_vocab = {w: i for i, w in gt.dump_vocab().items()}
    assert "<unk>" in g_vocab, "<unk> not in the LM tokenizer vocabulary"
    res["lm_tokenizer"] = {"vocab_size": len(g_vocab), "unk_index": g_vocab["<unk>"],
                           "specials": {w: g_vocab[w] for w in ("<s>", "</s>", "<unk>") if w in g_vocab}}
    drop_ids = {str(g_vocab[w]) for w in dropped if w in g_vocab}
    res["arpa"] = arpa_ngrams_with(drop_ids)

    toks = {f"lex_{n}": catrun.ensure_lexicon_tokenizer(n) for n in ("lg2p", "lvow")}
    toks.update({f"bpe_{s}": catrun.ensure_tokenizer("fa", f"train_{s}", s, force_identity=True) for s in ("1h", "10h", "full")})
    # full: round 1's fa_full_bpe500_id tokenizer (already ZWNJ-keeping), so round 1's S2 full model can be re-decoded
    # with the same 21,000-word graphs as every round-2 system
    res["tokenizers"] = {}
    for k, t in toks.items():
        tk = tknz.load(str(t))
        info = {"file": str(t), "type": type(tk).__name__, "vocab_size": tk.vocab_size}
        if k.startswith("lex"):
            info["units"] = [u for u, _ in sorted(tk._units.items(), key=lambda x: x[1])]
            info["excluded_from_tokenizer_lexicon"] = json.loads(t.with_suffix(".excluded.json").read_text(encoding="utf-8"))
        res["tokenizers"][k] = info
    flat = DATA / "lm" / "fa_flat0" / "flat0.arpa"
    flat.parent.mkdir(parents=True, exist_ok=True)
    uni = ["<unk>"] + [str(g_vocab[w]) for w in keep]
    flat.write_text("\\data\\\nngram 1=%d\n\n\\1-grams:\n" % (len(uni) + 2) + "-99\t<s>\n0\t</s>\n" +
                    "".join(f"0\t{u}\n" for u in uni) + "\n\\end\\\n", encoding="utf-8")
    res["flat0_arpa"] = {"file": str(flat), "unigrams": len(uni) + 2}
    res["graphs"] = {}
    for k, t in toks.items():
        for lm_name, arpa in (("fa_clean", LM / "4gram.arpa"), ("flat0", flat)):
            out = DATA / "graph" / "r2" / f"{t.stem}__{lm_name}"
            out.mkdir(parents=True, exist_ok=True)
            res["graphs"][f"{k}__{lm_name}"] = g = build(t, wl if k.startswith("bpe") else None, out, arpa)
            print(k, lm_name, json.dumps(g, ensure_ascii=False), flush=True)

    # phone labels / references: word -> phones via lexicon_all; words without a pronunciation are left out and counted
    res["labels"] = {}
    for name in ("lg2p", "lvow"):
        lex = dict(l.split("\t", 1) for l in lines(DATA / "lexicon" / name / "lexicon_all.txt"))
        d = DATA / "lexicon" / name / "labels"
        d.mkdir(parents=True, exist_ok=True)
        res["labels"][name] = {}
        for s in SETS:
            txt = decoding.read_text(DATA / "prep" / "fa" / s / "text")
            miss, n_w, out = collections.Counter(), 0, []
            for u in sorted(txt):
                ws = txt[u].split()
                n_w += len(ws)
                miss.update(w for w in ws if w not in lex)
                out.append(f"{u}\t{' '.join(lex[w] for w in ws if w in lex)}\n")
            (d / f"{s}.phn").write_text("".join(out), encoding="utf-8")
            res["labels"][name][s] = {"utts": len(txt), "words": n_w, "words_without_pron": sum(miss.values()),
                                      "word_types_without_pron": len(miss)}
            print(name, s, res["labels"][name][s], flush=True)
    (ROOT / "results/round2/step3_graphs.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote results/round2/step3_graphs.json")


if __name__ == "__main__":
    main()
