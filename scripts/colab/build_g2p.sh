#!/bin/bash
# Phonetisaurus (official source) + OpenFst 1.7.2 (the version Phonetisaurus' README documents) + the LanguageNet
# G2P models (uiuc-sst/g2ps), on a Colab VM (Ubuntu 24.04). Cached on Drive and restored if present:
#   gdrive:persian_asr/cache/ubuntu24.04/phonetisaurus_openfst172.tar.gz  (bin/phonetisaurus-g2pfst + OpenFst bins)
#   bash scripts/colab/build_g2p.sh   -> /root/persian_asr_local/tools/{phonetisaurus,openfst,g2ps}
# Acceptance test (README of uiuc-sst/g2ps): akan model, "ahyiakwa" -> "21.7336  a ç i a ɥ a˥"; exit 1 otherwise.
# History (PROGRESS.md): against Ubuntu's libfst 1.7.9 the build needs -std=c++17 and --no-as-needed, and then
# returns an EMPTY pronunciation for every word of every LanguageNet model, including the README example.
# (That attempt left cache/ubuntu24.04/phonetisaurus_bin.tar.gz on Drive; it is never restored by this script.)
set -euo pipefail
PHON_COMMIT=f08d3dfb10b8d619e665a9581d2a327bcc2504f7   # AdolfVonKleist/Phonetisaurus master, 2026-12-04
G2PS_COMMIT=ce8d8d83d46da10909e2ee4227e89a70ceaa7a7c   # uiuc-sst/g2ps master, 2026-12-04
OPENFST=openfst-1.7.2
T=/root/persian_asr_local/tools
CACHE=gdrive:persian_asr/cache/ubuntu24.04
TARBALL=phonetisaurus_openfst172.tar.gz
J=$(nproc)
mkdir -p "$T"
if [ ! -x "$T/phonetisaurus/bin/phonetisaurus-g2pfst" ]; then
  if rclone lsf "$CACHE/$TARBALL" 2>/dev/null | grep -q .; then
    rclone copy "$CACHE/$TARBALL" /tmp/ && tar -xzf "/tmp/$TARBALL" -C "$T"
    echo "[g2p] restored from Drive cache"
  else
    t0=$(date +%s)
    cd /tmp && rm -rf "$OPENFST" && curl -sfLO "https://www.openfst.org/twiki/pub/FST/FstDownload/$OPENFST.tar.gz"
    tar -xzf "$OPENFST.tar.gz" && cd "$OPENFST"
    ./configure --prefix="$T/openfst" --enable-static --disable-shared --enable-far --enable-ngram-fsts \
      >/tmp/openfst_configure.log 2>&1
    make -j"$J" >/tmp/openfst_make.log 2>&1 || { grep -m5 -B3 "error" /tmp/openfst_make.log; exit 1; }
    make install >/tmp/openfst_install.log 2>&1
    echo "[g2p] OpenFst 1.7.2 built in $(( $(date +%s) - t0 )) s"
    rm -rf /tmp/Phonetisaurus && git clone -q https://github.com/AdolfVonKleist/Phonetisaurus.git /tmp/Phonetisaurus
    cd /tmp/Phonetisaurus && git checkout -q "$PHON_COMMIT"
    ./configure --prefix="$T/phonetisaurus" --with-openfst-includes="$T/openfst/include" \
      --with-openfst-libs="$T/openfst/lib" >/tmp/phon_configure.log 2>&1
    make -j"$J" phonetisaurus-g2pfst >/tmp/phon_make.log 2>&1 || { grep -m5 -B3 "error" /tmp/phon_make.log; exit 1; }
    mkdir -p "$T/phonetisaurus/bin" && cp phonetisaurus-g2pfst "$T/phonetisaurus/bin/"
    tar -C "$T" -czf "/tmp/$TARBALL" phonetisaurus/bin openfst/bin
    echo "[g2p] Phonetisaurus @$PHON_COMMIT built; total $(( $(date +%s) - t0 )) s"
    CACHE_AFTER_TEST=1
  fi
fi
[ -d "$T/g2ps/.git" ] || git clone -q https://github.com/uiuc-sst/g2ps.git "$T/g2ps"
git -C "$T/g2ps" checkout -q "$G2PS_COMMIT"
for m in persian_2_2_2 akan_8_2_2; do
  [ -f "$T/g2ps/models/$m.fst" ] || gunzip -kf "$T/g2ps/models/$m.fst.gz"
done
got=$("$T/phonetisaurus/bin/phonetisaurus-g2pfst" --model="$T/g2ps/models/akan_8_2_2.fst" --word=ahyiakwa 2>/dev/null | tail -1)
echo "[g2p] acceptance: $got"
if [ "$(printf '%s' "$got" | cut -f3)" != "a ç i a ɥ a˥" ]; then
  echo "[g2p] FAIL: expected 'ahyiakwa<TAB>21.7336<TAB>a ç i a ɥ a˥' (uiuc-sst/g2ps README)" >&2
  exit 1
fi
if [ "${CACHE_AFTER_TEST:-0}" = 1 ]; then rclone copy "/tmp/$TARBALL" "$CACHE/" && echo "[g2p] cached on Drive"; fi
