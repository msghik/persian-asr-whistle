#!/bin/bash
# One line per event: Kaldi build finished/failed, restore phase finished, or a restore progress line every 10 min.
L=$HOME/joblogs; k=0; p1=0; p2=0; n=0
while true; do
  if [ $k = 0 ] && grep -q 'KALDI rc=' $L/kaldi.log 2>/dev/null; then grep 'KALDI rc=' $L/kaldi.log; k=1; fi
  if [ $p1 = 0 ] && grep -q '^p1 rc=' $L/restore.status; then grep '^p1' $L/restore.status; p1=1; fi
  if [ $p2 = 0 ] && grep -q '^p2 rc=' $L/restore.status; then grep '^p2' $L/restore.status; p2=1; fi
  if [ $k = 0 ] && ! tmux has-session -t =kaldi 2>/dev/null && ! grep -q 'KALDI rc=' $L/kaldi.log; then echo "kaldi session gone without a status"; k=1; fi
  if [ $p2 = 0 ] && ! tmux has-session -t =restore 2>/dev/null && ! grep -q '^p2 rc=' $L/restore.status; then echo "restore session gone without a status"; p1=1; p2=1; fi
  [ $k$p1$p2 = 111 ] && exit 0
  n=$((n+1)); [ $((n % 20)) = 0 ] && echo "restore: $(cat $L/restore_p*.log | grep ETA | tail -1 | cut -c21-)"
  sleep 30
done
