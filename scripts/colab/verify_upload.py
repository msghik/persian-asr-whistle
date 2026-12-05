#!/usr/bin/env python3
"""Check a Colab job's upload against Drive before its runtime is released (user rule 2026-12-05).

  python3 scripts/colab/verify_upload.py MANIFEST [--remote gdrive:persian_asr]

MANIFEST lines (written by scripts/colab/drive_io.sh manifest_run on the VM): "<run>/<path>\t<size>".
For each run, `rclone lsf -R` lists exp/<run> on Drive; every manifest file must be there with the same size
(extra files on Drive are fine: uploads use `rclone copy`). Exit 0 = verified, 1 = missing/mismatched files.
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
    want: dict[str, dict[str, int]] = collections.defaultdict(dict)
    for line in open(a.manifest, encoding="utf-8"):
        if "\t" not in line:
            continue
        path, size = line.rstrip("\n").rsplit("\t", 1)
        run, rel = path.split("/", 1)
        want[run][rel] = int(size)
    if not want:
        print("[verify] empty manifest")
        return 1
    bad = 0
    for run, files in sorted(want.items()):
        r = subprocess.run(["rclone", "lsf", "-R", "--files-only", "--format", "ps", "--separator", "\t",
                            "--tpslimit", "8", "--retries", "10", f"{a.remote}/exp/{run}"],
                           capture_output=True, text=True, timeout=900)
        if r.returncode:
            print(f"[verify] {run}: rclone lsf failed: {r.stderr.strip()[-300:]}")
            return 1
        have = {}
        for line in r.stdout.splitlines():
            p, s = line.rsplit("\t", 1)
            have[p] = int(s)
        missing = [f for f in files if f not in have]
        wrong = [f for f in files if f in have and have[f] != files[f]]
        bad += len(missing) + len(wrong)
        print(f"[verify] {run}: {len(files)} files in manifest, {len(files) - len(missing) - len(wrong)} on Drive "
              f"with the same size, {len(missing)} missing, {len(wrong)} size mismatch"
              + (f"; e.g. {(missing + wrong)[:3]}" if missing or wrong else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
