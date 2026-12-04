#!/usr/bin/env bash
# Run a lane of GPU jobs one after another with gpu_run.sh (each job gets its own runtime, released as soon as it ends).
#   bash scripts/colab/queue.sh LANE_NAME "RUN_ID|train args" ["RUN_ID|train args" ...]
# Budget guard (user rule, 2026-12-04): keep a 20% reserve of the 737.36-unit balance measured before the GPU runs,
# i.e. never start a job while the balance is below FLOOR (default 147.5 units).
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
LANE=$1; shift
FLOOR=${FLOOR:-147.5}
GPUS=${GPUS:-A100,L4}
for spec in "$@"; do
  RUN=${spec%%|*}; ARGS=${spec#*|}
  bal=$(timeout 120 colab usage 2>/dev/null | grep -o 'Current balance: [0-9.]*' | grep -o '[0-9.]*$')
  if [ -z "$bal" ]; then echo "[queue $LANE] $(date +%T) cannot read the balance; stopping before $RUN"; exit 3; fi
  if awk -v b="$bal" -v f="$FLOOR" 'BEGIN{exit !(b < f)}'; then
    echo "[queue $LANE] $(date +%T) balance $bal < floor $FLOOR; stopping before $RUN"; exit 4
  fi
  echo "[queue $LANE] $(date +%T) start $RUN (balance $bal) :: $ARGS"
  # shellcheck disable=SC2086
  bash "$REPO/scripts/colab/gpu_run.sh" "$GPUS" "$RUN" -- $ARGS
  echo "[queue $LANE] $(date +%T) end $RUN rc=$?"
done
echo "[queue $LANE] $(date +%T) lane finished"
