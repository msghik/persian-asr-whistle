#!/usr/bin/env bash
# VPS driver for ONE GPU job: create the runtime, run scripts/colab/gpu_job.sh, release the runtime the moment the
# job ends (DONE or FAILED, or the VM stops answering), and log the compute units spent.
#   bash scripts/colab/gpu_run.sh GPU RUN_ID -- <train.py args>
#   e.g. bash scripts/colab/gpu_run.sh A100 fa_P1-lg2p_10h_s0 -- --system P1 --lexicon lg2p --lang fa --size 10h
# Env: TESTS=1 also runs pytest (incl. the CUDA-only test_cat_ctc_patch) on the GPU before the job (in gpu_job.sh).
# Units: `colab usage` balance just before `colab new` and just after `colab stop`. The delta includes any other
# runtime alive at the same time (the CPU VM, 0.26 units/h, measured), so the log also records the usage rate seen
# while the job ran; units_gpu = delta - CPU_RATE * (hours another runtime was seen alive, sampled at every poll).
# GPU jobs run one at a time (scripts/colab/queue.sh), so the only other runtime can be the CPU VM. (The first version
# assumed the CPU VM was always alive and under-counted the benchmark by 0.85 units; corrected in the csv.)
# -> results/round2/gpu_units.csv (one line per run segment)
set -uo pipefail
GPU=$1; RUN=$2; shift 2; [ "${1:-}" = "--" ] && shift
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
CX="bash $HERE/cx.sh"
S=g$(date +%m%d%H%M%S)
CPU_RATE=${CPU_RATE:-0.26}; OTHER_S=0   # seconds during which another runtime (the CPU VM) was seen alive
OUT=$REPO/results/round2/gpu_units.csv
bal() { colab usage 2>/dev/null | grep -o 'balance: [0-9.]*' | awk '{print $2}'; }
rate() { colab usage 2>/dev/null | grep -o 'rate: [0-9.]*' | awk '{print $2}'; }
B0=$(bal); T0=$(date +%s)
echo "[gpu_run] $RUN on $GPU, session $S, balance before $B0"
# A100 assignment can fail with "503 Service Unavailable" (no capacity, 2026-12-04): retry the same GPU type only
# GPU may be a preference list, e.g. A100,L4 (user 2026-12-04: use an A100 whenever one is free, else L4):
# every attempt tries the types in order.
ok=
for k in $(seq 1 ${NEW_TRIES:-6}); do
  for G in ${GPU//,/ }; do
    if colab new -s "$S" --gpu "$G" </dev/null > /tmp/colab_new_$S.log 2>&1; then ok=1; GPU=$G; break 2; fi
    echo "[gpu_run] $(date +%T) colab new $G failed (attempt $k): $(grep -o 'Service Unavailable\|Too Many Requests\|Forbidden\|quota[^ ]*' /tmp/colab_new_$S.log | head -1)"
    colab sessions </dev/null 2>/dev/null | grep -q "\[$S\]" && { ok=1; GPU=$G; break 2; }   # assigned despite the error
  done
  sleep ${NEW_WAIT:-300}
done
[ -n "$ok" ] || { echo "[gpu_run] no $GPU runtime after ${NEW_TRIES:-6} attempts; nothing was started"; exit 1; }
echo "[gpu_run] assigned $GPU ($S)"
B0=$(bal); T0=$(date +%s)   # count units from the assignment on
stop_vm() {
  [ -n "${STOPPED:-}" ] && return; STOPPED=1
  $CX wipe "$S" >/dev/null 2>&1 || true
  colab stop -s "$S" </dev/null >/dev/null 2>&1 || colab stop -s "$S" </dev/null
  T1=$(date +%s); sleep 20; B1=$(bal)
  H=$(python3 -c "print(round(($T1-$T0)/3600,3))")
  U=$(python3 -c "d=float('$B0')-float('$B1'); print(round(d - $CPU_RATE*$OTHER_S/3600, 2))")
  [ -f "$OUT" ] || echo "run_id,gpu,session,start,end,runtime_h,balance_before,balance_after,usage_rate_seen,units_gpu,status" > "$OUT"
  echo "$RUN,$GPU,$S,$(date -d @$T0 +%FT%T),$(date -d @$T1 +%FT%T),$H,$B0,$B1,${RATE_SEEN:-},$U,${STATUS:-unknown}; other runtime alive ~$((OTHER_S / 60)) min" >> "$OUT"
  echo "[gpu_run] released $S after $H h; balance $B0 -> $B1; units for this GPU run ~ $U; status ${STATUS:-unknown}"
}
trap stop_vm EXIT INT TERM
$CX push "$S" >/dev/null && $CX secrets "$S" >/dev/null || { STATUS="FAILED setup"; exit 1; }
# setup + tests run inside the detached job (a long synchronous `colab exec` lost its connection, 2026-12-04)
$CX bg "$S" "$RUN" "TESTS=${TESTS:-0} bash /content/persian-asr-whistle/scripts/colab/gpu_job.sh $RUN -- $*" || { STATUS="FAILED launch"; exit 1; }
RATE_SEEN=$(rate)
fails=0
while sleep 120; do
  n_s=$(timeout 120 colab sessions </dev/null 2>/dev/null | grep -c '^\[')
  [ "${n_s:-0}" -gt 1 ] && OTHER_S=$((OTHER_S + 120))
  st=$(timeout 200 $CX run "$S" "cat /content/logs/$RUN.status; tail -c 400 /content/logs/$RUN.log | tail -2" 120 2>/dev/null)
  if [ -z "$st" ] || ! grep -q '__EXIT__ 0' <<<"$st"; then
    fails=$((fails + 1)); echo "[gpu_run] $(date +%T) no answer ($fails)"
    [ $fails -ge 5 ] && { STATUS="FAILED vm unreachable"; break; }
    continue
  fi
  fails=0
  echo "[gpu_run] $(date +%T) $(grep -v __EXIT__ <<<"$st" | tr '\n' ' ' | cut -c1-300)"
  if grep -q '^DONE' <<<"$st"; then STATUS=DONE; break; fi
  if grep -q '^FAILED' <<<"$st"; then STATUS=$(grep -m1 '^FAILED' <<<"$st"); break; fi
done
$CX run "$S" "tail -40 /content/logs/$RUN.log" 120 2>/dev/null | grep -v __EXIT__ > "$REPO/results/round2/logs_$RUN.tail" || true
[ "$STATUS" = DONE ]
