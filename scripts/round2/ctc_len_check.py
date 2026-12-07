"""How often does a CTC G2P (input = characters, output = phones, as in JSA-SPG) violate the CTC length rule on Persian?

Per utterance: T = number of input symbols (letters + one space symbol between words, ZWNJ counted as a symbol),
U = phones of the lexicon pronunciation (first pronunciation of each word), R = adjacent identical phones (need a blank between).
CTC needs T >= U + R. Only utterances whose words are all in the lexicon are counted (others reported separately).
Usage: python ctc_len_check.py DATA_DIR OUT_JSON
"""
import json, sys
from pathlib import Path

D = Path(sys.argv[1])


def load_lex(p):
    lex = {}
    for line in open(p, encoding="utf-8"):
        w, _, ph = line.rstrip("\n").partition("\t")
        if w and w not in lex:
            lex[w] = ph.split()
    return lex


out = {}
for lname in ("lg2p", "lvow"):
    lex = load_lex(D / "lexicon" / lname / "lexicon_all.txt")
    for split in ("train_full", "test"):
        n = bad = oov = 0
        bad_k = {2: 0, 3: 0}
        ratios = []
        for line in open(D / "prep/fa" / split / "text", encoding="utf-8"):
            parts = line.strip().split(None, 1)
            if len(parts) < 2:
                continue
            words = parts[1].split()
            if any(w not in lex for w in words):
                oov += 1
                continue
            T = sum(len(w) for w in words) + len(words) - 1
            ph = [p for w in words for p in lex[w]]
            U = len(ph)
            R = sum(1 for a, b in zip(ph, ph[1:]) if a == b)
            n += 1
            ratios.append(U / T)
            bad += (U + R > T)
            for k in bad_k:
                bad_k[k] += (U + R > k * T)   # each input symbol repeated k times
        ratios.sort()
        q = lambda f: round(ratios[int(f * (len(ratios) - 1))], 3) if ratios else None
        out[f"{lname}/{split}"] = dict(utts_checked=n, utts_with_word_not_in_lexicon=oov, utts_violating_ctc=bad,
                                       pct_violating=round(100 * bad / max(n, 1), 2),
                                       pct_violating_if_input_repeated_2x=round(100 * bad_k[2] / max(n, 1), 2),
                                       pct_violating_if_input_repeated_3x=round(100 * bad_k[3] / max(n, 1), 2),
                                       phones_per_input_symbol_p50=q(.5), p90=q(.9), p99=q(.99), max=q(1.0))
        print(lname, split, out[f"{lname}/{split}"])
Path(sys.argv[2]).write_text(json.dumps(out, indent=1, ensure_ascii=False))
