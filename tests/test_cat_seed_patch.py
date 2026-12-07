"""CAT patch 3: the training batch order follows --seed; seed 0 is CAT's original order."""
import re
from pathlib import Path

import pytest

cat_manager = pytest.importorskip("cat.shared.manager")
data = pytest.importorskip("cat.shared.data")


class _Set:
    def __len__(self):
        return 1005


def _order(seed: int, epoch: int) -> list:
    # the seed expression is the one in the patched manager.py
    src = Path(cat_manager.__file__).read_text()
    m = re.findall(r"^\s+seed=args\.seed \* (\d+),$", src, flags=re.M)
    assert len(m) == 1, "manager.py is not patched (scripts/patch_cat.py)"
    s = data.BatchDistSampler(_Set(), mode="batch", global_batch_size=32, num_replicas=1, rank=0, local_rank=0,
                              seed=seed * int(m[0]))
    s.set_epoch(epoch)
    return [list(b) for b in s]


def _original(epoch: int) -> list:
    s = data.BatchDistSampler(_Set(), mode="batch", global_batch_size=32, num_replicas=1, rank=0, local_rank=0)
    s.set_epoch(epoch)
    return [list(b) for b in s]


def test_seed0_unchanged():
    assert all(_order(0, e) == _original(e) for e in range(4))


def test_seeds_differ_and_are_not_shifted_epochs():
    seed0 = [_original(e) for e in range(600)]
    for s in (1, 2):
        assert _order(s, 1) == _order(s, 1)
        assert all(_order(s, e) not in seed0 for e in range(3))
    assert _order(1, 1) != _order(2, 1)
