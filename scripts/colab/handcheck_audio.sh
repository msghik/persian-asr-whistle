#!/usr/bin/env bash
# Step 5 (Colab CPU): export the 100 hand-check clips to Drive handcheck_audio/<id>.mp3 (user request 2026-12-05).
# The raw CV 27.0 audio is not kept on Drive (step 2 kept it only on that day's VM), so the archive is downloaded
# again from Mozilla Data Collective (11.2 GB; key from /root/.mdc.env, never printed), only the 100 clips are
# extracted, uploaded with MD5 verification (`rclone check`), and the archive is deleted.
set -euo pipefail
REPO=/content/persian-asr-whistle
D=/root/persian_asr_data
RAW=/root/hc_raw
CSV=$D/handcheck/handcheck_100.csv
mkdir -p "$RAW" "$D/handcheck/audio"
[ -f "$CSV" ] || rclone copy gdrive:persian_asr/handcheck "$D/handcheck" --include "/handcheck_100.csv" --tpslimit 8
python3 -c "
import csv
ids=[r['id'] for r in csv.DictReader(open('$CSV', encoding='utf-8-sig'))]
assert len(ids)==100, len(ids)
open('$RAW/members.txt','w').write(''.join(f'cv-corpus-27.0-2026-09-11/fa/clips/{u}.mp3\n' for u in ids))
"
if [ ! -f "$RAW/done" ]; then
  set -a; . /root/.mdc.env; set +a
  python3 - <<'PY'
import time, datacollective as dc
t = time.time()
p = dc.download_dataset("cmu5xazgy00finq074vaqo1b3", download_directory="/root/hc_raw", show_progress=False, extract=False)
print("downloaded", p, round(time.time() - t), "s", flush=True)
PY
  A=$(ls "$RAW"/*.tar.gz | head -1); ls -l "$A"; sha256sum "$A"
  tar -xzf "$A" -C "$RAW" -T "$RAW/members.txt"
  rm -f "$A"; touch "$RAW/done"
fi
cp "$RAW"/cv-corpus-27.0-2026-09-11/fa/clips/*.mp3 "$D/handcheck/audio/"
n=$(ls "$D/handcheck/audio"/*.mp3 | wc -l); echo "clips: $n"; [ "$n" = 100 ]
rclone copy "$D/handcheck/audio" gdrive:persian_asr/handcheck_audio --tpslimit 8 --retries 10
rclone check "$D/handcheck/audio" gdrive:persian_asr/handcheck_audio --one-way --tpslimit 8 && echo "VERIFIED 100 clips (MD5)"
