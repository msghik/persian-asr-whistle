#!/bin/bash
# Kaldi minimal build (scripts/build_kaldi_min.sh, round 1) on a Colab VM, cached on Drive:
#   gdrive:persian_asr/cache/ubuntu24.04/kaldi_min.tar.gz  (kaldi tree after the script's whitelist shrink)
#   gdrive:persian_asr/cache/ubuntu24.04/cat_latgen.tar.gz (CAT src/bin incl. latgen-faster)
# Restored at the same absolute paths if present (the build is static, so no LD_LIBRARY_PATH is needed).
#   bash scripts/colab/build_kaldi_colab.sh
set -euo pipefail
REPO=/content/persian-asr-whistle
T=/root/persian_asr_local/tools
CACHE=gdrive:persian_asr/cache/ubuntu24.04
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libopenblas-dev liblapack-dev liblapacke-dev gfortran \
  automake autoconf libtool sox zlib1g-dev bc pigz >/dev/null
if [ -x "$T/kaldi/src/bin/compute-wer" ] && [ -x "$T/CAT/src/bin/latgen-faster" ]; then
  echo "[kaldi] already present"; exit 0
fi
if rclone lsf "$CACHE/kaldi_min.tar.gz" 2>/dev/null | grep -q . && rclone lsf "$CACHE/cat_latgen.tar.gz" 2>/dev/null | grep -q .; then
  rclone copy "$CACHE/kaldi_min.tar.gz" /tmp/ && rclone copy "$CACHE/cat_latgen.tar.gz" /tmp/
  tar -C "$T" -xzf /tmp/kaldi_min.tar.gz && tar -C "$T/CAT" -xzf /tmp/cat_latgen.tar.gz
  echo "[kaldi] restored from Drive cache"
else
  t0=$(date +%s)
  bash "$REPO/scripts/build_kaldi_min.sh" "$T/kaldi" "$T/CAT" "$(nproc)"
  echo "[kaldi] built in $(( $(date +%s) - t0 )) s"
  tar -C "$T" -I pigz -cf /tmp/kaldi_min.tar.gz kaldi
  tar -C "$T/CAT" -I pigz -cf /tmp/cat_latgen.tar.gz src/bin
  rclone copy /tmp/kaldi_min.tar.gz "$CACHE/" && rclone copy /tmp/cat_latgen.tar.gz "$CACHE/"
  echo "[kaldi] cached on Drive ($(du -h /tmp/kaldi_min.tar.gz | cut -f1))"
fi
ls "$T/kaldi/src/fstbin/fstdeterminizestar" "$T/kaldi/src/lmbin/arpa2fst" "$T/CAT/src/bin/latgen-faster"
