#!/bin/bash
# All tests, with the optional inputs present (Whistle-small and the LibriSpeech dummy parquet from HF, CUDA available).
REPO=$(cd "$(dirname "$0")/../.." && pwd)
. "$REPO/scripts/lease/env.sh"
export PERSIAN_ASR_DATA=$HOME/persian_asr_data CAT_DIR=$HOME/persian_asr_local/tools/CAT TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export KALDI_ROOT=$HOME/persian_asr_local/tools/kaldi
export LIBRI_DUMMY_PARQUET=$HOME/persian_asr_data/pretrained/librispeech_asr_dummy/clean/validation-00000-of-00001.parquet
export WHISTLE_SMALL_DIR=$HOME/persian_asr_data/pretrained/whistle-small
cd "$REPO" && python -m pytest -v -rs tests 2>&1 | grep -E "ctc_patch|SKIP|FAIL|ERROR|passed|failed"
