#!/usr/bin/env python3
"""List (never delete) the surplus training checkpoints on Drive -> OUT/remove.txt (paths) and OUT/plan.tsv (path, size, md5).

  python3 -I scripts/lease/drive_cleanup_plan.py OUT_DIR REPO_DIR

Candidates are only exp/fa_*/check/checkpoint.<epoch>e<step>s.pt of FINISHED runs (check/best-3.pt on Drive). Kept: the 3 best by dev
loss and the latest (from the run's checkpoint.list on Drive), best-3.pt, checkpoint.pt, checkpoint.list, and every checkpoint whose
name appears in results*/REPORT*/scores/ckpt.json files. A run is skipped if a file to be kept is missing on Drive.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

out, repo = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
REMOTE = "gdrive:persian_asr"


def rclone(*a):
    return subprocess.run(["rclone", *a, "--tpslimit", "8"], check=True, capture_output=True, text=True).stdout


L = [x for x in json.loads(rclone("lsjson", "-R", "--files-only", "--hash", f"{REMOTE}/exp"))]
size = {x["Path"]: x for x in L}
assert len(size) == len(L), "duplicate names on Drive"
NUM = re.compile(r"^(fa_[^/]+)/check/(checkpoint\.\d+e\d+s\.pt)$")

# names referenced anywhere in results / report / scoring outputs: (file text) -> checkpoint names, with or without a run id
ref_files = [p for p in repo.glob("results/**/*") if p.suffix in (".csv", ".json", ".md", ".txt")] + list(repo.glob("*REPORT*.md")) + list(repo.glob("RESULTS*.md"))
ref = {}
for p in ref_files:
    for n in re.findall(r"checkpoint\.\d+e\d+s\.pt", p.read_text(encoding="utf-8", errors="replace")):
        ref.setdefault(n, set()).add(str(p.relative_to(repo)))
score_json = [x["Path"] for x in L if re.search(r"(ckpt|per|scores_r2[^/]*|run_info)\.json$", x["Path"])]
for p in score_json:
    for n in re.findall(r"checkpoint\.\d+e\d+s\.pt", rclone("cat", f"{REMOTE}/exp/{p}")):
        ref.setdefault(n, set()).add(p)

remove = []
for run in sorted({m.group(1) for p in size if (m := NUM.search(p))}):
    have = {m.group(2) for p in size if (m := NUM.search(p)) and m.group(1) == run}
    if f"{run}/check/best-3.pt" not in size:
        print(f"SKIP {run}: not finished (no best-3.pt on Drive)")
        continue
    cl = []
    for line in rclone("cat", f"{REMOTE}/exp/{run}/check/checkpoint.list").splitlines():
        if line.strip() and not line.startswith("#"):
            _, s, m, _, path = line.split()[:5]
            cl.append((float.fromhex(m), int(s, 16), path.split("/")[-1]))
    keep = {c[2] for c in sorted(cl, key=lambda c: c[0])[:3]} | {cl[-1][2]}
    if not keep <= have:
        print(f"SKIP {run}: files to keep are missing on Drive: {sorted(keep - have)}")
        continue
    kept_ref = {n for n in have - keep if n in ref}
    rm = sorted(have - keep - kept_ref)
    print(f"{run}: {len(have)} numbered, keep {len(keep)} (best-3 + latest){f' + referenced {sorted(kept_ref)}' if kept_ref else ''}, remove {len(rm)}")
    if rm:
        print("   keep  ", *sorted(keep))
    for n in rm:
        x = size[f"{run}/check/{n}"]
        remove.append(x)
        print(f"   REMOVE {x['Size']:>13,} B  {x['Path']}")
(out / "remove.txt").write_text("".join(x["Path"] + "\n" for x in remove))
(out / "plan.tsv").write_text("".join(f"{x['Path']}\t{x['Size']}\t{x['Hashes']['md5']}\n" for x in remove))
print(f"TOTAL {len(remove)} files, {sum(x['Size'] for x in remove):,} B; references scanned in {len(ref_files)} local and {len(score_json)} Drive files")
