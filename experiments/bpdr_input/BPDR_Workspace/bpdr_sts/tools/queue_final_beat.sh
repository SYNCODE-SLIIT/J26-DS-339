#!/bin/bash
# Beat Judge version 1 for the app (part 6, nobody left out) and its repeats. bash tools/queue_final_beat.sh 0|1 (two halves that can run together); safe to start again.
export PYTHONPATH="src;tools" OPENBLAS_NUM_THREADS=1; PY="../../.venv/Scripts/python.exe -W ignore -X utf8 -B"; R=results/reader; n=0; HALF=$1
for j in "6 0" "6 1" "6 2" "0 1" "1 1" "2 1" "3 1" "4 1" "5 1" "0 2" "1 2" "2 2" "3 2" "4 2" "5 2"; do f=${j% *}; s=${j#* }
  if [ $((n++ % 2)) = "$HALF" ] && [ ! -f $R/beat/test_$f$s.pkl ]; then
    until [ "$(powershell -NoProfile -Command '[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB*10)')" -gt 18 ]; do sleep 30; done
    $PY tools/train_beat.py $f $s 1000 beat >> $R/logs/beat1_$f$s.txt 2>&1; tail -n 1 $R/logs/beat1_$f$s.txt
  fi; done
