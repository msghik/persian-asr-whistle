import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("s0", Path(__file__).resolve().parents[1] / "scripts/round2/step0_text_stats.py")
s0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s0)
Z = s0.ZWNJ


def test_variant_groups_anchor_on_zwnj_only():
    lines = [f"من می{Z}روم به خانه{Z}ها", "من می روم", "میروم کتاب ها را", f"ما در خانه{Z}ها", f"مادر کتاب{Z}ها"]
    var, summ = s0.variant_groups(lines)
    got = {g["key"]: (g["zwnj"], g["joined"], g["space"]) for g in var}
    assert got == {"میروم": (1, 1, 1), "کتابها": (1, 0, 1)}   # "ما در"/"مادر" not grouped (no ZWNJ form)
    assert summ["groups_with_3_spellings"] == 1
    assert summ["tokens_in_variant_groups"] == 3 + 4   # میروم: 1+1+2 tokens; کتابها: 1+2 tokens


def test_canonicalizer_is_evidence_gated():
    c = s0.canonicalizer({f"می{Z}روم", f"کتاب{Z}ها"})
    assert c("من می روم") == f"من می{Z}روم"
    assert c("میروم") == f"می{Z}روم"
    assert c("میز") == "میز"                # joined rewrite only with lexical evidence
    assert c("کتاب ها") == f"کتاب{Z}ها"
    assert c("تنها") == "تنها"
