#!/usr/bin/env python3
"""Check a Colab job's upload against Drive before its runtime is released (user rule 2026-12-05).

  python3 scripts/colab/verify_upload.py MANIFEST [--remote gdrive:persian_asr]

MANIFEST lines (written by scripts/colab/drive_io.sh manifest_run on the VM): "<run>/<path>\t<size>[\t<md5>]".
For each run, `rclone lsf -R` lists exp/<run> on Drive with sizes and MD5s (Drive stores them); every manifest file
must be there with the same size and, when the manifest has one, the same MD5 (a size check alone missed zero-filled
shards, 2026-12-05). Extra files on Drive are fine (uploads use `rclone copy`). Exit 0 = verified, 1 = not.
"""
from __future__ import annotations

import argparse
import collections
import subprocess
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--remote", default="gdrive:persian_asr")
    a = ap.parse_args()
    want: dict[str, dict[str, tuple[int, str]]] = collections.defaultdict(dict)
    for line in open(a.manifest, encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        if len(f) not in (2, 3):
            continue
        run, rel = f[0].split("/", 1)
        want[run][rel] = (int(f[1]), f[2] if len(f) == 3 else "")
    if not want:
        print("[verify] empty manifest")
        return 1
    bad = 0
    for run, files in sorted(want.items()):
        r = subprocess.run(["rclone", "lsf", "-R", "--files-only", "--format", "psh", "--hash", "MD5", "--separator", "\t",
                            "--tpslimit", "8", "--retries", "10", f"{a.remote}/exp/{run}"],
                           capture_output=True, text=True, timeout=900)
        if r.returncode:
            print(f"[verify] {run}: rclone lsf failed: {r.stderr.strip()[-300:]}")
            return 1
        have = {}
        for line in r.stdout.splitlines():
            p, s, h = line.split("\t")
            have[p] = (int(s), h)
        missing = [f for f in files if f not in have]
        wrong = [f for f in files if f in have and (have[f][0] != files[f][0] or (files[f][1] and have[f][1] != files[f][1]))]
        bad += len(missing) + len(wrong)
        print(f"[verify] {run}: {len(files)} files in manifest, {len(files) - len(missing) - len(wrong)} on Drive "
              f"with the same size and MD5, {len(missing)} missing, {len(wrong)} size/MD5 mismatch"
              + (f"; e.g. {(missing + wrong)[:3]}" if missing or wrong else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
