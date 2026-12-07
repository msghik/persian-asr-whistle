#!/bin/bash
# Run a repo python script with this machine's environment:  scripts/lease/py.sh <script.py> [args]   (cwd = repo root)
REPO=$(cd "$(dirname "$0")/../.." && pwd)
. "$REPO/scripts/lease/env.sh"
export PERSIAN_ASR_DATA=$HOME/persian_asr_data CAT_DIR=$HOME/persian_asr_local/tools/CAT TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export KALDI_ROOT=$HOME/persian_asr_local/tools/kaldi
cd "$REPO" && exec python "$@"
