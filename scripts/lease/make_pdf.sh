#!/bin/bash
# REPORT.md -> REPORT.pdf with the home-directory toolchain (scripts/lease/pdf_deps.sh); fails unless exactly one page.
REPO=$(cd "$(dirname "$0")/../.." && pwd)
. "$REPO/scripts/lease/env.sh"
export LD_LIBRARY_PATH=$HOME/sysroot/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
cd "$REPO" && python scripts/report_pdf.py REPORT.md REPORT.pdf
rc=$?
grep -a -o "BaseFont */[A-Za-z+-]*" REPORT.pdf | sort -u | tr '\n' ' '; echo
exit $rc
