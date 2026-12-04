from persian_asr import label_errors as le


def test_affricates_merged():
    assert le.merge_affricates("t ʃ e".split()) == ["tʃ", "e"]
    assert le.merge_affricates("ɾ o ɒ d z".split())[-1] == "dʒ"


def test_classify_categories():
    c = le.classify("m i k o n æ d", "m j k n d")          # می‌کند vs L-G2P
    assert (c["j_vs_i"], c["missing_o"], c["missing_æ"], c["missing_short_vowel"]) == (1, 1, 1, 2)
    c = le.classify("b u d", "b o d")
    assert c["o_vs_u_v"] == 1 and c["missing_short_vowel"] == 0
    c = le.classify("k e", "k h")                           # silent h: e substituted by h -> missing e
    assert c["missing_e"] == 1 and c["other_sub"] == 0
    c = le.classify("x ɒ n e +e", "x ɒ n h")                 # ezafe marker
    assert c["ezafe"] == 1


def test_merge_affricates_tie_bar():
    assert le.merge_affricates(["t͡ʃ", "e"]) == ["tʃ", "e"]
    assert le.merge_affricates(["d͡ʒ"]) == ["dʒ"]
