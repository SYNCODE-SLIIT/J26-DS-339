"""Training with melody-only keys against normal training, for each way of finding the key.  python -m p5a.newkey_diff"""
import json
from .config import RUNS
from .metrics import bootstrap
for t in ("val", "test"):
    a, b = (json.loads((RUNS / f"auto/R06/newkey_{t}_{n}.json").read_text()) for n in ("J_key+BiLSTM_key", "J_long+BiLSTM"))
    S = lambda h: [dict(hit=x, n=n) for x, n in zip(h, a["n"])]
    for x, y in (("J_key", "J_long"), ("BiLSTM_key", "BiLSTM"), ("J_key+BiLSTM_key", "J_long+BiLSTM")):
        for k in ("true key", "current key", "learned key", "soft 2"):
            print(t, x, "-", y, "|", k, round(a[x][k] - b[y][k], 2), [round(100 * float(v), 2) for v in bootstrap(S(a[x]["songs"][k]), S(b[y]["songs"][k]))])
    print(t, "all changes together (soft 2) - old mix with the old finder", [round(100 * float(v), 2) for v in bootstrap(S(a["J_key+BiLSTM_key"]["songs"]["soft 2"]), S(b["J_long+BiLSTM"]["songs"]["current key"]))])
