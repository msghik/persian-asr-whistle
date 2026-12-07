#!/bin/bash
# PDF toolchain without sudo: weasyprint (pip) + pango/fonts .debs unpacked into ~/sysroot (only packages not installed).
cd ~/sysroot/debs || exit 1
PK=$(apt-cache depends --recurse --no-recommends --no-suggests --no-conflicts --no-breaks --no-replaces --no-enhances \
      libpango-1.0-0 libpangoft2-1.0-0 libpangocairo-1.0-0 poppler-utils fonts-noto-core 2>/dev/null | grep '^\w' | sort -u)
NEED=""
for p in $PK; do dpkg -s "$p" >/dev/null 2>&1 || NEED="$NEED $p"; done
echo "downloading: $(echo $NEED | wc -w) packages"
for p in $NEED; do apt-get download "$p" >/dev/null 2>&1 || echo "dl failed $p"; done
for d in *.deb; do dpkg -x "$d" ~/sysroot; done
. "$(dirname "$0")/env.sh" 2>/dev/null
export VIRTUAL_ENV=$HOME/venvs/asr
uv pip install -q weasyprint==62.3 pydyf==0.10.0 markdown==3.7 2>&1 | tail -2
mkdir -p ~/.config/fontconfig
printf '<?xml version="1.0"?><fontconfig><dir>%s/sysroot/usr/share/fonts</dir></fontconfig>\n' "$HOME" > ~/.config/fontconfig/fonts.conf
