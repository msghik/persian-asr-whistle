"""Round-2 (D9) metrics, identical for every system (S1/S2 subword, P1/P0 phoneme).

All four text metrics use the round-1 CAT-compatible scorer (`decoding.score`, jiwer alignment per utterance,
missing hypotheses count as empty) on the round-1 normalized text:

- wer          : WER as written (ZWNJ is a word-internal character).
- wer_zwnj_sp  : WER after ZWNJ -> space in both reference and hypothesis.
- cer          : standard CER (round 1): whitespace removed, every other character (incl. ZWNJ) is a unit.
- cer_segfree  : segmentation-free CER: all spaces AND ZWNJ removed from both sides, then characters.
- per          : phone error rate; references and hypotheses are space-separated phone strings.
"""
from __future__ import annotations

from . import decoding

ZWNJ = "‌"


def _zwnj_sp(d: dict[str, str]) -> dict[str, str]:
    return {k: " ".join(v.replace(ZWNJ, " ").split()) for k, v in d.items()}


def _segfree(d: dict[str, str]) -> dict[str, str]:
    return {k: v.replace(ZWNJ, "").replace(" ", "") for k, v in d.items()}


def d9_text(refs: dict[str, str], hyps: dict[str, str]) -> dict[str, float]:
    return {
        "wer": decoding.score(refs, hyps)["er"],
        "wer_zwnj_sp": decoding.score(_zwnj_sp(refs), _zwnj_sp(hyps))["er"],
        "cer": decoding.score(refs, hyps, cer=True)["er"],
        "cer_segfree": decoding.score(_segfree(refs), _segfree(hyps), cer=True)["er"],
    }


def per(ref_phones: dict[str, str], hyp_phones: dict[str, str]) -> float:
    """PER over space-separated phone strings (phones may be multi-character, e.g. pʰ, tʃ)."""
    return decoding.score(ref_phones, hyp_phones)["er"]
