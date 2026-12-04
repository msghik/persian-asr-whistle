from persian_asr import metrics_r2 as m

Z = m.ZWNJ


def test_d9_text_metrics():
    ref = {"a": f"من می{Z}روم خانه"}
    m1 = m.d9_text(ref, {"a": "من می روم خانه"})          # space instead of ZWNJ
    assert m1["wer"] == 66.67                              # 1 sub + 1 ins over 3 words
    assert m1["wer_zwnj_sp"] == 0.0
    assert m1["cer_segfree"] == 0.0
    assert m1["cer"] > 0                                   # ZWNJ is a character in standard CER
    m2 = m.d9_text(ref, {"a": "منمیروم خانه"})             # joined: only segmentation differs
    assert m2["cer_segfree"] == 0.0 and m2["wer_zwnj_sp"] > 0


def test_per_multichar_phones():
    assert m.per({"a": "pʰ æ r"}, {"a": "pʰ æ r"}) == 0.0
    assert m.per({"a": "pʰ æ r"}, {"a": "p æ r"}) == 33.33
