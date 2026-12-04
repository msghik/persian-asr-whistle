#!/bin/bash
# Bootstrap a Colab VM (Ubuntu 24.04, Python 3.13, torch 2.14.1 preinstalled; measured 2026-12-04).
# Run on the VM after `cx.sh push` and `cx.sh secrets`:
#   bash /content/persian-asr-whistle/scripts/colab/vm_setup.sh [restore-spec ...]
# restore-spec: paths under gdrive:persian_asr to copy to $DATA (default: the round-1 essentials
# needed for step 0/1: prep, lm, tok, exp, pretrained, smoke, cat_ws, repo_results).
# Uses the system Python (same torch as round 1, 2.14.1); no venv.
set -euo pipefail
REPO=/content/persian-asr-whistle
export DATA=${PERSIAN_ASR_DATA:-/root/persian_asr_data}
export TOOLS=/root/persian_asr_local/tools
REMOTE=gdrive:persian_asr
mkdir -p "$DATA" "$TOOLS" /content/logs
CAT_COMMIT=$(python3 -c "import re;print(re.search(r'CAT_COMMIT = \"(\w+)\"', open('$REPO/src/persian_asr/config.py').read()).group(1))")
WEBDATASET_COMMIT=$(python3 -c "import re;print(re.search(r'WEBDATASET_COMMIT = \"(\w+)\"', open('$REPO/src/persian_asr/config.py').read()).group(1))")

t0=$(date +%s)
if ! command -v rclone >/dev/null; then
  curl -sLo /tmp/rclone.zip https://downloads.rclone.org/v1.68.2/rclone-v1.68.2-linux-amd64.zip
  (cd /tmp && unzip -oq rclone.zip && cp rclone-v1.68.2-linux-amd64/rclone /usr/local/bin/ && chmod 755 /usr/local/bin/rclone)
fi
[ -f /root/.config/rclone/rclone.conf ] || { echo "rclone.conf missing: run cx.sh secrets first" >&2; exit 1; }

# Python deps (system interpreter)
uv pip install --system -q -r "$REPO/requirements-dev.txt" datacollective==0.8.1
[ -d "$TOOLS/CAT/.git" ] || git clone -q https://github.com/thu-spmi/CAT.git "$TOOLS/CAT"
git -C "$TOOLS/CAT" checkout -q "$CAT_COMMIT"
python3 "$REPO/scripts/patch_cat.py" "$TOOLS/CAT"
uv pip install --system -q "$REPO/third_party/cat_ext_stubs"
uv pip install --system -q --no-deps -e "$TOOLS/CAT"
uv pip install --system -q "git+https://github.com/webdataset/webdataset.git@$WEBDATASET_COMMIT"
# KenLM python module: master.zip ships a pre-generated kenlm.cpp that does not compile on Python 3.13
# (_PyGen_SetStopIterationValue removed); regenerate it with a current Cython first.
if ! python3 -c "import kenlm" 2>/dev/null; then
  rm -rf /tmp/kenlm_py && mkdir -p /tmp/kenlm_py && cd /tmp/kenlm_py
  curl -sLo k.zip https://github.com/kpu/kenlm/archive/master.zip && unzip -q k.zip && cd kenlm-master
  uv pip install --system -q cython
  python3 -m cython -3 --cplus python/kenlm.pyx -o python/kenlm.cpp
  uv pip install --system -q .
  cd /content
fi
uv pip install --system -q -e "$REPO"
echo "[setup] python deps + CAT ready in $(( $(date +%s) - t0 )) s"

# Restore from Drive (rclone copy never deletes on either side)
SPECS=("$@")
[ ${#SPECS[@]} -gt 0 ] || SPECS=(prep lm tok exp pretrained smoke cat_ws repo_results init)
[ "${SPECS[0]}" = none ] && SPECS=()   # GPU jobs: gpu_job.sh restores only what the run needs
for s in "${SPECS[@]+"${SPECS[@]}"}"; do
  rclone copy "$REMOTE/$s" "$DATA/$s" --transfers 16 --checkers 32 \
    --exclude "**/decode/*/fst_*/lat/**" --exclude "exp/*/check/checkpoint.*"
done
echo "[setup] restored ${SPECS[*]} in $(( $(date +%s) - t0 )) s"
python3 - <<EOF
import torch, sys, platform
print("[setup] python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-", "|", platform.platform())
EOF
