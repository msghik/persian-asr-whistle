from persian_asr import lexicon as lx


def test_ou_symbol_corrections():
    assert lx.ou_symbol_corrections("ʔ aː u k ɒ d o".split()) == "ʔ a u k ɒ d o".split()
    assert lx.ou_symbol_corrections("p x ʃ k n d h".split())[0] == "pʰ"
    assert lx.ou_symbol_corrections("f ɾ x n d h".split()) == "f r x n d h".split()
    assert lx.ou_symbol_corrections("b ɾ g ɾ d j".split()) == "b r ɡ r d j".split()


def test_ou_word_fixes():
    assert lx.l_g2p_pron("بغلیمون", "b ɣ l j m o n") == "b æ ɣ æ l i m u n"
    assert lx.l_g2p_pron("می‌گذرونن", "m j g ð r u n") == "m i ɡ æ z r u n u n"
