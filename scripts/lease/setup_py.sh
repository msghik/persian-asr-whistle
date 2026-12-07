#!/bin/bash
# CAT (pinned + patched), KenLM, webdataset and the repo into ~/venvs/asr. No sudo: build deps come from ~/sysroot.
set -uo pipefail
W=$1; T=$HOME/persian_asr_local/tools
. ""$(dirname "$0")/env.sh""
export VIRTUAL_ENV=$HOME/venvs/asr
CC=$(grep -oP 'CAT_COMMIT = "\K\w+' "$W/src/persian_asr/config.py")
[ -d "$T/CAT/.git" ] || git clone -q https://github.com/thu-spmi/CAT.git "$T/CAT"
git -C "$T/CAT" checkout -q "$CC"; git -C "$T/CAT" rev-parse HEAD
"$VIRTUAL_ENV/bin/python" "$W/scripts/patch_cat.py" "$T/CAT"
uv pip install -q "$W/third_party/cat_ext_stubs" 2>&1 | tail -3
uv pip install -q --no-deps -e "$T/CAT" 2>&1 | tail -3
uv pip install -q "git+https://github.com/webdataset/webdataset.git@d7334016f44a03c4a385971aa835c4f460d3f30a" 2>&1 | tail -3
uv pip install -q -e "$W" 2>&1 | tail -3
uv pip install -q https://github.com/kpu/kenlm/archive/master.zip 2>&1 | tail -8
"$VIRTUAL_ENV/bin/python" -c "import cat, cat.ctc.train, kenlm, webdataset, persian_asr; print('imports ok', persian_asr.__file__)"
