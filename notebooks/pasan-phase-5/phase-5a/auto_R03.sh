#!/bin/sh
# R03: J_ft against partial-credit targets. One seed at each strength, then two more seeds of the better one (validation).
cd "$(dirname "$0")" || exit 1
SEEDS=0 ./auto_train.sh R03 3 J_ft J_soft10 J_soft25
best=$(../../../.venv/bin/python -c "
import json
a = {n: json.load(open(f'runs/auto/R03/{n}@s0.json'))['result']['acc'] for n in ('J_soft10', 'J_soft25')}
print(max(a, key=a.get))") || exit 1
echo "chosen on validation: $best"
SEEDS="1 2" ./auto_train.sh R03 3 J_ft "$best"
