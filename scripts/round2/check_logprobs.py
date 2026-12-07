#!/usr/bin/env python3
"""Full-read check of a run's log-prob shards before scoring (Colab CPU).

  python scripts/round2/check_logprobs.py RUN_ID [--sets dev test]

For each set: every decode/<set>/ark/decode.*.ark is read in full (persian_asr.decoding.arks_complete: 16 shards,
every utterance of the set exactly once, all values finite) and its MD5 is printed (to compare with Drive's MD5,
which rclone also checks on download). Exit 1 if any set is incomplete.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from persian_asr import catrun, decoding  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--sets", nargs="+", default=["dev", "test"])
    a = ap.parse_args()
    ok = True
    for s in a.sets:
        d = catrun.DATA / "exp" / a.run_id / "decode" / s / "ark"
        utts = set(decoding.read_text(catrun.DATA / "prep/fa" / s / "text"))
        tar = d.with_suffix(".tar")  # runs uploaded after 2026-12-05 keep the shards packed in ark/../ark.tar
        if tar.exists():
            print(s, tar.name, tar.stat().st_size, hashlib.md5(tar.read_bytes()).hexdigest(), flush=True)
            if not decoding.arks_complete(d, utts):
                for f in d.glob("decode.*.ark"):
                    f.unlink()
                with tarfile.open(tar) as t:
                    t.extractall(d.parent, filter="data")
        for f in sorted(d.glob("decode.*.ark")):
            print(s, f.name, f.stat().st_size, hashlib.md5(f.read_bytes()).hexdigest(), flush=True)
        good = decoding.arks_complete(d, utts)
        print(f"{a.run_id} {s}: {'COMPLETE' if good else 'INCOMPLETE'} ({len(utts)} utterances expected)", flush=True)
        ok &= good
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
