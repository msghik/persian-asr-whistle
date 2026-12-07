#!/bin/bash
# Frees LOCAL disk only (never touches Drive). For a seed run whose upload was MD5-verified against Drive (UPLOAD_VERIFIED):
#  - remove decode/<set>/ark.tar if it equals the unpacked ark/ next to it; hard-link checkpoint.pt to the identical numbered checkpoint;
# and once it is also scored with the scoring upload verified ("[upload_scoring] RUN ok=1" in score_queue.log):
#  - remove the lattices (regenerable, never uploaded) and the unpacked log-probs (Drive has decode/<set>/ark.tar).
for e in "$HOME"/persian_asr_data/exp/fa_*_s[12]; do
  r=$(basename "$e"); [ -f "$e/UPLOAD_VERIFIED" ] || continue
  scored=0; [ -f "$e/decode/scores_r2.json" ] && grep -qF "[upload_scoring] $r ok=1" "$HOME/joblogs/score_queue.log" && scored=1
  for s in dev test; do
    d=$e/decode/$s
    [ -f "$d/ark.tar" ] && tar -df "$d/ark.tar" -C "$d" >/dev/null 2>&1 && rm "$d/ark.tar" && echo "$r: removed local $s/ark.tar"
    [ $scored = 1 ] && [ -d "$d/ark" ] && rm -r "$d/ark" "$d"/fst_*/lat && echo "$r: removed local $s log-probs and lattices"
  done
  n=$(ls -t "$e"/check/checkpoint.*s.pt 2>/dev/null | head -1); c=$e/check/checkpoint.pt
  [ -n "$n" ] && [ ! "$n" -ef "$c" ] && cmp -s "$n" "$c" && ln -f "$n" "$c" && echo "$r: linked checkpoint.pt"
done
exit 0
