"""R05: does leaving out songs with little chord variety help? python -m p5a.r05_report"""
import pickle

import numpy as np

from .auto import AUTO, GROUP, evals
from .auto_report import diff, load

R, R2 = load("R04"), load("R02")
E, G = evals(), GROUP.numpy()
f = lambda d: {k: round(100 * float(v), 2) for k, v in d.items()}
for s in ("val", "test"):
    print("==", s)
    for n in ("J_ft", "J_var", "BiLSTM"):
        r = [v["result"] for k, v in R.items() if k.split("|")[0].split("@")[0] == n and k.endswith("|" + s)]
        print(n, {k: round(float(np.mean([x[k] for x in r])), 3) for k in ("acc", "func", "change_f1", "macro_f1", "uniq", "uniq_true", "nll")}, [round(x["acc"], 4) for x in r])
    for a, b in (("J_var", "J_ft"), ("J_var_avg", "J_ft_avg"), ("BiLSTM", "J_ft"), ("J_ft+BiLSTM", "J_ft_avg"), ("J_var+BiLSTM", "J_ft+BiLSTM"), ("J_ft+J_var", "J_ft_avg"), ("J_ft+J_var+BiLSTM", "J_ft+BiLSTM")):
        print(a, "-", b, f(diff(R, a, R, b, s)))
    print("BiLSTM R04-R02", f(diff(R, "BiLSTM", R2, "BiLSTM", s)), "| mix R04-R02", f(diff(R, "J_ft+BiLSTM", R2, "J_ft+BiLSTM", s)))
    m = np.concatenate([p["eval"] for p in E[s]])
    y = np.concatenate([p["y"] for p in E[s]])[m]
    for n in ("J_ft", "J_var", "BiLSTM"):
        L = pickle.loads((AUTO / f"R04/avg_{n}.pkl").read_bytes())[s]
        q = np.concatenate(L)[m]
        p = q.argmax(1)
        share = [np.bincount(l[e["eval"]].argmax(1), minlength=84).max() / e["eval"].sum() for l, e in zip(L, E[s])]
        print(n, "avg: recall T/PD/D", [round(float((G[p] == k)[G[y] == k].mean()), 3) for k in range(3)], "| songs with one chord on >half the beats", round(float(np.mean(np.array(share) > .5)), 3),
              "| top3", round(float((np.argsort(-q, 1)[:, :3] == y[:, None]).any(1).mean()), 4))
    print("true songs with one chord on >half", round(float(np.mean([np.bincount(e["y"][e["eval"]]).max() / e["eval"].sum() > .5 for e in E[s]])), 3))
