#!/bin/bash
# Merge every scored seed run, rebuild CIs / tables / seed summary / REPORT.md / REPORT.pdf, check them, copy to Drive (copy only, MD5 check).
# Can be run at any time (interim or final); stops at the first failure. Git is done separately.
set -eo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"
PY="bash scripts/lease/py.sh"; DST=gdrive:persian_asr/results
bash scripts/lease/merge_all.sh | tail -1
$PY scripts/round2/bootstrap_ci.py > /dev/null
$PY scripts/round2/headline_r2.py > /dev/null
$PY scripts/round2/seed_summary.py > /dev/null
$PY scripts/round2/report_r2.py
$PY scripts/round2/report_r2.py --check
$PY scripts/round2/check_report_r2.py
bash scripts/lease/make_pdf.sh
INC=(--include "results_r2*.csv" --include "bootstrap_ci.*" --include "headline_r2.md" --include "seed_summary.*" --include "ctc_len_check.json")
rclone copy results/round2 $DST/round2 "${INC[@]}" --tpslimit 4 --retries 10 -q
rclone check results/round2 $DST/round2 --one-way "${INC[@]}"
rclone copy . $DST --include "/REPORT.md" --include "/REPORT.pdf" --tpslimit 4 --retries 10 -q
rclone check . $DST --one-way --include "/REPORT.md" --include "/REPORT.pdf"
rclone copy docs $DST/docs --include "plan_jsa_persian.md" -q
rclone check docs $DST/docs --one-way --include "plan_jsa_persian.md"
# download folder for the user
for f in docs/plan_jsa_persian.md REPORT.pdf; do rclone copy "$f" gdrive:persian_asr/for_mohammad --tpslimit 4 -q; done
rclone check . gdrive:persian_asr/for_mohammad --one-way --include "/REPORT.pdf"
echo "FINALIZE OK"
