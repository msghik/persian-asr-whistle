"""Typed label-error analysis: align a lexicon's phone string to a reference and classify the differences.

Used for the step-0 50-word check and the step-5 hand-check sheet. Categories (per reference word/utterance):
- missing_short_vowel : a reference short vowel (æ, e, o) aligned to a deletion or to a different phone
                        (counted per vowel token, by vowel);
- j_vs_i              : reference i aligned to hypothesis j (or reference j to hypothesis i);
- o_vs_u_v            : reference u or v aligned to hypothesis o (or reference o to u/v);
- ezafe               : reference ends in an ezafe vowel marked with a trailing "+e" token (hand-check sheet
                        convention) that the hypothesis lacks;
- other_sub / other_del / other_ins : all remaining edit operations.
Affricates may be written as one token (tʃ, dʒ, t͡ʃ, d͡ʒ) or two (t ʃ, d z); both sides are normalized to one token first.
"""
from __future__ import annotations

SHORT = ("æ", "e", "o")
_AFFRICATES = {("t", "ʃ"): "tʃ", ("d", "ʒ"): "dʒ", ("d", "z"): "dʒ"}


def merge_affricates(ph: list[str]) -> list[str]:
    out: list[str] = []
    for p in ph:
        p = p.replace("\u0361", "")  # t͡ʃ -> tʃ, d͡ʒ -> dʒ (tie bar is notation only)
        if out and (out[-1], p) in _AFFRICATES:
            out[-1] = _AFFRICATES[(out[-1], p)]
        else:
            out.append(p)
    return out


def align(ref: list[str], hyp: list[str]) -> list[tuple[str | None, str | None]]:
    """Levenshtein alignment (unit costs; ties prefer substitution, then deletion)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)
    i, j, out = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            out.append((ref[i - 1], hyp[j - 1])); i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            out.append((ref[i - 1], None)); i -= 1
        else:
            out.append((None, hyp[j - 1])); j -= 1
    return out[::-1]


def classify(ref: str, hyp: str) -> dict[str, int]:
    r = ref.split()
    ezafe_ref = bool(r) and r[-1] == "+e"
    if ezafe_ref:
        r = r[:-1] + ["e"]
    rr, hh = merge_affricates(r), merge_affricates(hyp.split())
    c = {k: 0 for k in ("missing_short_vowel", "missing_æ", "missing_e", "missing_o", "j_vs_i", "o_vs_u_v",
                        "ezafe", "other_sub", "other_del", "other_ins", "ref_phones")}
    c["ref_phones"] = len(rr)
    ops = align(rr, hh)
    if ezafe_ref and (not ops or ops[-1][1] != "e"):
        c["ezafe"] += 1
        if ops and ops[-1][0] == "e":
            ops = ops[:-1]
    for a, b in ops:
        if a == b:
            continue
        if a in SHORT and b != a:
            c["missing_short_vowel"] += 1
            c[f"missing_{a}"] += 1
        elif (a, b) in (("i", "j"), ("j", "i")):
            c["j_vs_i"] += 1
        elif (a in ("u", "v") and b == "o") or (a == "o" and b in ("u", "v")):
            c["o_vs_u_v"] += 1
        elif a is None:
            c["other_ins"] += 1
        elif b is None:
            c["other_del"] += 1
        else:
            c["other_sub"] += 1
    return c
