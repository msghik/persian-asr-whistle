#!/bin/bash
# VPS-side helpers to drive a Colab VM through `colab exec` (colab ssh returns HTTP 403 on this account).
#   cx.sh run  SESSION 'shell cmd' [timeout_s]   run synchronously, stream output, exit with the command's status
#   cx.sh bg   SESSION JOB 'shell cmd'            start detached (setsid nohup); log /content/logs/JOB.log
#   cx.sh tail SESSION JOB [n]                    last n lines of the job log + whether it is still running
#   cx.sh push SESSION                            upload this repo (tracked + untracked, not ignored) over /content/persian-asr-whistle
#                                                 (extracts in place: never deletes, so results written on the VM survive)
#   cx.sh secrets SESSION                         upload rclone.conf (+ ~/.mdc.env if present); never printed
#   cx.sh wipe SESSION                            delete the secrets from the VM (teardown)
set -euo pipefail
ACT=$1; S=$2; shift 2
REPO=$(cd "$(dirname "$0")/../.." && pwd)
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
py_run() {  # $1 = bash command line, $2 = timeout
  python3 - "$1" > "$TMP/job.py" <<'PY'
import json, sys
cmd = sys.argv[1]
print(f"""import subprocess, sys
p = subprocess.Popen(["bash", "-c", {json.dumps(cmd)}], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
for line in p.stdout:
    print(line, end="", flush=True)
p.wait()
print("__EXIT__", p.returncode, flush=True)
""")
PY
  colab exec -s "$S" --timeout "${2:-600}" -f "$TMP/job.py" </dev/null | tee "$TMP/out"
  rc=$(grep -o '__EXIT__ [0-9-]*' "$TMP/out" | tail -1 | cut -d' ' -f2)
  [ "${rc:-1}" = 0 ]
}
case $ACT in
  run)  py_run "$1" "${2:-600}" ;;
  bg)   JOB=$1; CMD=$2
        printf '%s\n' "$CMD" > "$TMP/$JOB.sh"
        colab upload -s "$S" "$TMP/$JOB.sh" "/content/_job_$JOB.sh" </dev/null >/dev/null
        py_run "mkdir -p /content/logs /content/jobs; mv /content/_job_$JOB.sh /content/jobs/$JOB.sh; cd /content; setsid nohup bash /content/jobs/$JOB.sh > /content/logs/$JOB.log 2>&1 < /dev/null & echo \$! > /content/logs/$JOB.pid; echo started $JOB pid \$(cat /content/logs/$JOB.pid)" 60 ;;
  tail) JOB=$1; N=${2:-30}
        py_run "tail -n $N /content/logs/$JOB.log; if kill -0 \$(cat /content/logs/$JOB.pid) 2>/dev/null; then echo '[RUNNING]'; else echo '[STOPPED]'; fi" 120 ;;
  push) (cd "$REPO" && git ls-files -co --exclude-standard -z | tar --null -czf "$TMP/repo.tgz" -T -)
        colab upload -s "$S" "$TMP/repo.tgz" /content/repo.tgz </dev/null >/dev/null
        py_run "mkdir -p /content/persian-asr-whistle && tar -xzf /content/repo.tgz -C /content/persian-asr-whistle && rm /content/repo.tgz && echo pushed" 120 ;;
  secrets) # colab upload returns HTTP 500 if the target directory is missing: upload into /content, then move.
        colab upload -s "$S" "$HOME/.config/rclone/rclone.conf" /content/_rclone.conf </dev/null >/dev/null
        if [ -f "$HOME/.mdc.env" ]; then colab upload -s "$S" "$HOME/.mdc.env" /content/_mdc.env </dev/null >/dev/null; fi
        py_run "umask 077; mkdir -p /root/.config/rclone && mv /content/_rclone.conf /root/.config/rclone/rclone.conf && chmod 600 /root/.config/rclone/rclone.conf; if [ -f /content/_mdc.env ]; then mv /content/_mdc.env /root/.mdc.env && chmod 600 /root/.mdc.env; fi; ls /root/.config/rclone/rclone.conf /root/.mdc.env 2>&1 | sed 's/^/present: /'" 60 ;;
  wipe) py_run "rm -f /root/.config/rclone/rclone.conf /root/.mdc.env; echo secrets removed" 60 ;;
  *) echo "unknown action $ACT" >&2; exit 2 ;;
esac
