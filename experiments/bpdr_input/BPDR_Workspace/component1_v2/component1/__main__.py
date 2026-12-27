"""python -m component1 RECORDING.wav OUT_FOLDER"""
import json, sys
from . import prepare
if len(sys.argv) != 3: sys.exit(__doc__)
r = prepare(sys.argv[1], sys.argv[2]); print(json.dumps({k: r[k] for k in ("handoff_status", "message", "accepted_audio", "warnings")}, indent=1)); sys.exit(0 if r["accepted_audio"] else 2)
