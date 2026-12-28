#!/bin/sh
# Usage: auto_train.sh RUN PARALLEL NAME... | trains 3 seeds of each model (or SEEDS="0") on the CPU at macOS background priority.
# Measured on 27 Dec 2026 (extraction seconds per second of audio, normally 0.30-0.31):
#   9 processes with nice: ~0.48 | 2 with nice: 0.42 | 2 with taskpolicy -b: 0.31 | 6 with taskpolicy -b: 0.35, no faster overall.
# So while extraction is running, always use taskpolicy -b (the default here) and at most 3 processes.
# FAST=1 skips the background priority. Use it only when extraction is stopped. Finished or running seeds are skipped, so it is safe to rerun.
cd "$(dirname "$0")" || exit 1
run=$1; par=$2; shift 2
export P5A_DEV=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
mkdir -p runs/logs
slow="taskpolicy -b nice -n 10"; [ -n "$FAST" ] && slow=""
count() { pgrep -f "^[^ ]*[Pp]ython -m p5a.auto train" | wc -l; }
for s in ${SEEDS:-0 1 2}; do for n in "$@"; do
  [ -f "runs/auto/$run/$n@s$s.json" ] && continue
  pgrep -f "p5a.auto train $run $n $s" >/dev/null && continue
  while [ "$(count)" -ge "$par" ]; do sleep 10; done
  $slow ../../../.venv/bin/python -m p5a.auto train "$run" "$n" "$s" > "runs/logs/${run}_$n@s$s.log" 2>&1 &
  sleep 5
done; done
while [ "$(count)" -gt 0 ]; do sleep 10; done
tail -qn1 runs/logs/"$run"_*.log
