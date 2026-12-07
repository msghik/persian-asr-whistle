#!/bin/bash
# Local copy only: feats.scp point at /root/persian_asr_data (Colab); rewrite to this home. Originals kept as feats.scp.colab.
cd ~/persian_asr_data/prep/fa || exit 1
for f in */feats.scp; do
  if grep -q '/root/persian_asr_data' "$f"; then cp -n "$f" "$f.colab"; sed -i 's|/root/persian_asr_data|/home/cc/persian_asr_data|g' "$f"; echo "rewrote $f"; fi
done
head -1 dev/feats.scp
echo "--- other files still mentioning /root/:"
grep -rl '/root/' . 2>/dev/null | grep -v '\.colab$\|\.ark$' | head
ls feats | wc -l
rm -rf ~/persian_asr_data/exp/bench_fa_P1-lg2p_10h_s1
