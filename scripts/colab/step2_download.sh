#!/usr/bin/env bash
# Step 2a (Colab CPU): CV 27.0 Persian audio from Mozilla Data Collective -> /root/persian_asr_data/raw/cv27_fa,
# plus a symlink /home/cc/persian_asr_data -> /root/persian_asr_data so the round-1 wav.scp paths resolve unchanged.
# The key is read from /root/.mdc.env (uploaded by cx.sh secrets) and never printed.
set -euo pipefail
D=/root/persian_asr_data; RAW=$D/raw/cv27_fa
mkdir -p "$RAW" /home/cc
[ -e /home/cc/persian_asr_data ] || ln -s "$D" /home/cc/persian_asr_data
set -a; . /root/.mdc.env; set +a
if [ ! -d "$RAW/cv-corpus-27.0-2026-09-11/fa/clips" ]; then
  python3 - <<'PY'
import time, datacollective as dc
t = time.time()
p = dc.download_dataset("cmu5xazgy00finq074vaqo1b3", download_directory="/root/persian_asr_data/raw/cv27_fa",
                        show_progress=False, extract=False)
print("downloaded", p, round(time.time() - t), "s", flush=True)
PY
  A=$(ls "$RAW"/*.tar.gz | head -1); ls -l "$A"; sha256sum "$A"
  tar -xzf "$A" -C "$RAW"; rm -f "$A"
fi
ls "$RAW"; du -sh "$RAW"
for s in train_full dev test; do
  n=$(wc -l < $D/prep/fa/$s/wav.scp)
  miss=$(cut -f2 $D/prep/fa/$s/wav.scp | while read -r f; do [ -f "$f" ] || echo x; done | wc -l)
  echo "$s wav.scp=$n missing_files=$miss"
done
