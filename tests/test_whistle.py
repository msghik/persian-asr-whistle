from collections import OrderedDict

import pytest
import torch

from conftest import requires_cat
from persian_asr import whistle

TINY = dict(num_cells=2, idim=80, hdim=32, conv="vgg2l", num_heads=4, kernel_size=15)


def _fake_whistle_ckpt(path, n_phones=75):
    m = whistle.build_conformer(n_phones, TINY)
    sd = OrderedDict(("module.encoder." + k, v) for k, v in m.state_dict().items())
    torch.save({"model": sd}, path)
    return sd


@requires_cat
def test_make_s2_init_replaces_only_classifier(tmp_path):
    src, out = tmp_path / "w.pt", tmp_path / "s2.pt"
    sd = _fake_whistle_ckpt(src)
    rep = whistle.make_s2_init(src, out, vocab_size=500, seed=0)
    new = torch.load(out, weights_only=False)["model"]
    assert tuple(new["module.encoder.classifier.weight"].shape) == (500, 32)
    assert tuple(new["module.encoder.classifier.bias"].shape) == (500,)
    for k, v in sd.items():
        if "classifier" not in k:
            assert torch.equal(new[k], v), k
    assert rep["reinitialised"]["module.encoder.classifier.weight"] == [500, 32]
    assert rep["dropped"]["module.encoder.classifier.weight"] == [75, 32]
    assert (tmp_path / "s2.pt.json").is_file()
    # loads strictly into a 500-class model, like CAT's init_model path does
    m = whistle.build_conformer(500, TINY)
    m.load_state_dict(whistle.encoder_state_from_checkpoint({"model": new}), strict=True)


@requires_cat
def test_make_s2_init_is_seeded_and_does_not_touch_global_rng(tmp_path):
    src = tmp_path / "w.pt"
    _fake_whistle_ckpt(src)
    torch.manual_seed(123)
    before = torch.rand(1)
    torch.manual_seed(123)
    whistle.make_s2_init(src, tmp_path / "a.pt", 500, seed=7)
    after = torch.rand(1)
    assert torch.equal(before, after)
    whistle.make_s2_init(src, tmp_path / "b.pt", 500, seed=7)
    a = torch.load(tmp_path / "a.pt", weights_only=False)["model"]["module.encoder.classifier.weight"]
    b = torch.load(tmp_path / "b.pt", weights_only=False)["model"]["module.encoder.classifier.weight"]
    assert torch.equal(a, b)


def test_encoder_state_rejects_foreign_keys():
    with pytest.raises(ValueError):
        whistle.encoder_state_from_checkpoint({"model": {"foo.bar": torch.zeros(1)}})


@requires_cat
def test_real_whistle_small_loads(whistle_small_dir):
    m = whistle.load_encoder_for_inference(whistle_small_dir / "best-3.pt")
    n = sum(p.numel() for p in m.parameters())
    assert abs(n / 1e6 - 90.01) < 0.05  # 90.011673 M verified 2026-11-24
    assert m.classifier.weight.shape == (75, 512)


def test_make_p1_init_maps_rows_by_unit(tmp_path):
    import torch
    from collections import OrderedDict
    from persian_asr import whistle
    w_key, b_key = whistle.CLASSIFIER_KEYS
    W = torch.arange(4 * 3, dtype=torch.float32).reshape(4, 3)
    sd = OrderedDict([("module.encoder.x", torch.ones(2)), (w_key, W), (b_key, torch.arange(4.0))])
    src = tmp_path / "src.pt"
    torch.save({"model": sd}, src)
    whistle_units = {"<s>": 0, "<unk>": 1, "a": 2, "b": 3}
    new_units = {"<s>": 0, "<unk>": 1, "b": 2, "pʰ": 3}
    rep = whistle.make_p1_init(src, whistle_units, new_units, tmp_path / "out.pt", seed=0, row_copies={})
    out = torch.load(tmp_path / "out.pt")["model"]
    assert torch.equal(out[w_key][2], W[3]) and out[b_key][2] == 3.0          # "b" row copied from Whistle row 3
    assert torch.equal(out[w_key][0], W[0]) and torch.equal(out[w_key][1], W[1])
    assert not torch.equal(out[w_key][3], W[3]) and rep["added_units"][0]["unit"] == "pʰ"
    assert rep["classifier"] == {"whistle_shape": [4, 3], "new_shape": [4, 3], "rows_loaded_from_whistle": 3,
                                 "rows_copied_from_related_whistle_unit": 0, "rows_added_random": 1}
    assert torch.equal(out["module.encoder.x"], torch.ones(2))
    rep2 = whistle.make_p1_init(src, whistle_units, new_units, tmp_path / "out2.pt", seed=0, row_copies={})
    assert torch.equal(torch.load(tmp_path / "out2.pt")["model"][w_key], out[w_key])  # seeded


def test_make_p1_init_copies_p_row_into_p_aspirated(tmp_path):
    import torch
    from collections import OrderedDict
    from persian_asr import whistle
    w_key, b_key = whistle.CLASSIFIER_KEYS
    W = torch.arange(4 * 3, dtype=torch.float32).reshape(4, 3)
    torch.save({"model": OrderedDict([(w_key, W), (b_key, torch.arange(4.0))])}, tmp_path / "src.pt")
    rep = whistle.make_p1_init(tmp_path / "src.pt", {"<s>": 0, "<unk>": 1, "p": 2, "t͡ʃ": 3},
                               {"<s>": 0, "<unk>": 1, "pʰ": 2, "t͡ʃ": 3}, tmp_path / "o.pt", seed=0)  # default copies
    out = torch.load(tmp_path / "o.pt")["model"]
    assert torch.equal(out[w_key][2], W[2]) and out[b_key][2] == 2.0
    assert rep["copied_units"]["pʰ"] == {"new_row": 2, "copied_from_whistle_unit": "p", "whistle_row": 2}
    assert rep["classifier"]["rows_added_random"] == 0 and rep["classifier"]["rows_loaded_from_whistle"] == 3
