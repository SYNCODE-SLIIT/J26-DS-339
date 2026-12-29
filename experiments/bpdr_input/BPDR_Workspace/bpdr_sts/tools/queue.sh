#!/bin/bash
# Trains what is still missing, one after the other. Safe to start again: finished parts are skipped, the beat model goes on from its last save.
# bash tools/queue.sh beat | key      (from the bpdr_sts folder)
export PYTHONPATH="src;tools" OPENBLAS_NUM_THREADS=1      # without this each run reserves 1.2 GB for nothing
PY="../../.venv/Scripts/python.exe -W ignore -X utf8 -B"; R=results/reader; L=$R/logs
room() { until [ "$(powershell -NoProfile -Command '[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB*10)')" -gt 20 ]; do sleep 30; done; }      # wait for 2 GB free
if [ "$1" = beat ]; then
  for f in 0 1 2 3 4 5; do [ -f $R/beat_v3/test_${f}0.pkl ] || { room; $PY tools/train_beat.py $f 0 2000 beat_v3 >> $L/beat3_$f.txt 2>&1; }; done
  $PY tools/check_whole.py beat_v3; $PY tools/compare_beats.py beat:0 beat_v3:0
else
  for s in 1 2; do for f in 0 1 2 3 4 5; do [ -f $R/key/test_$f$s.pkl ] || { room; $PY tools/train_key.py $f $s 1200 > $L/key_$f$s.txt 2>&1; }; done; done
  for s in 0 1 2; do [ -f $R/key/test_6$s.pkl ] || { room; $PY tools/train_key.py 6 $s 1200 > $L/key_6$s.txt 2>&1; }; done
  [ -f $R/final/finder_none0.pt ] || { room; $PY tools/train_reader.py none 0 1200 final > $L/final_finder.txt 2>&1; }
  tail -qn 2 $L/key_?[12].txt $L/key_60.txt; tail -n 5 $L/final_finder.txt; ls $R/final
fi
