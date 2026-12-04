"""Pronunciation lexicons for the phoneme systems (round 2).

L-G2P: LanguageNet Iranian Persian Phonetisaurus model (uiuc-sst/g2ps models/persian_2_2_2.fst) + Prof. Ou's
       section-3 corrections (docs/lang_process_eng.md): remove the length mark ː, p -> pʰ, ɾ -> r, g -> ɡ,
       and two whole-word fixes.
G2P input (D4): the word with ZWNJ removed (joined form), unless step 0 decides otherwise.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

ZWNJ = "‌"

# Prof. Ou, docs/lang_process_eng.md section 3: whole-word fixes, given as (G2P output -> corrected).
# The two words are named in section 2 of the doc (بغلیمون, میگذرونن).
OU_WORD_FIXES = {
    "بغلیمون": ("b ɣ l j m o n", "b æ ɣ æ l i m u n"),
    "میگذرونن": ("m j g ð r u n", "m i ɡ æ z r u n u n"),
}
# Prof. Ou section 4: the 27-phone set of his corrected lexicon.
OU_PHONE_SET_27 = ["a", "b", "d", "e", "f", "h", "i", "j", "k", "l", "m", "n", "o", "pʰ", "r", "s", "t", "u",
                   "x", "z", "æ", "ɒ", "ɡ", "ɣ", "ʃ", "ʒ", "ʔ"]


def ou_symbol_corrections(phones: list[str]) -> list[str]:
    """Prof. Ou section 3 symbol rules, applied per phone token: ː removed, p -> pʰ, ɾ -> r, g -> ɡ."""
    out = []
    for p in phones:
        p = p.replace("ː", "")
        if not p:
            continue
        p = {"p": "pʰ", "ɾ": "r", "g": "ɡ"}.get(p, p)
        out.append(p)
    return out


def l_g2p_pron(word: str, raw_g2p: str) -> str:
    """L-G2P pronunciation of `word` from the raw Phonetisaurus output (space-separated phones)."""
    key = word.replace(ZWNJ, "")
    if key in OU_WORD_FIXES:
        return OU_WORD_FIXES[key][1]
    return " ".join(ou_symbol_corrections(raw_g2p.split()))


def phonetisaurus_batch(binary: Path, model: Path, words: list[str], nbest: int = 1) -> dict[str, list[tuple[float, str]]]:
    """Run phonetisaurus-g2pfst on a word list; returns word -> [(score, phones)] (best first).
    Words with no output are absent from the result."""
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write("\n".join(words) + "\n")
        wl = f.name
    p = subprocess.run([str(binary), f"--model={model}", f"--wordlist={wl}", f"--nbest={nbest}"],
                       capture_output=True, text=True, encoding="utf-8")
    Path(wl).unlink()
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-2000:])
    out: dict[str, list[tuple[float, str]]] = {}
    for line in p.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        w, score, phones = parts[0], parts[1], parts[2]
        out.setdefault(w, []).append((float(score), " ".join(phones.split())))
    return out
