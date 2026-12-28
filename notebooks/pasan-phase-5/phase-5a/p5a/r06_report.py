"""R06: more songs, and 256 beats of context instead of 64. python -m p5a.r06_report"""
import numpy as np
import torch

from .auto import CKPT, corpus, evals, make
from .auto_report import diff, load
from .train import predict, score

torch.set_num_threads(3)
R, R4, R1 = load("R06"), load("R04"), load("R01")
f = lambda d: {k: round(100 * float(v), 2) for k, v in d.items()}
for s in ("val", "test"):
    print("==", s)
    for n in ("J_ft", "BiLSTM", "J_long"):
        r = [v["result"] for k, v in R.items() if k.split("|")[0].split("@")[0] == n and k.endswith("|" + s)]
        print(n, {k: round(float(np.mean([x[k] for x in r])), 3) for k in ("acc", "func", "change_f1", "macro_f1", "uniq", "uniq_true", "nll")})
    for a, b in (("J_long", "J_ft"), ("J_long_avg", "J_ft_avg"), ("J_long+BiLSTM", "J_ft+BiLSTM"), ("J_ft+J_long+BiLSTM", "J_long+BiLSTM"), ("J_long+BiLSTM", "J_long_avg")):
        print(a, "-", b, f(diff(R, a, R, b, s)))
    for n in ("J_ft", "BiLSTM", "J_ft+BiLSTM"):
        print("more data", n, "R06-R04", f(diff(R, n, R4, n, s)))
    print("more data J_ft R06-R01", f(diff(R, "J_ft", R1, "J_ft", s)))
    print("new best - old best (R05 mix)", f(diff(R, "J_long+BiLSTM", R4, "J_ft+BiLSTM", s)))
# Does J_long use the long context, or is it just a better-tuned model? Same weights, shorter windows.
E = evals()
for t in ("val", "test"):
    for L in (64, 128, 256, 512):
        c, a = corpus(E[t], L), []
        for s in range(3):
            m = make("J_long")
            m.load_state_dict(torch.load(CKPT / f"auto/R06/J_long@s{s}.pt", weights_only=False)["model"])
            a.append(score(predict(m, c), c.songs)[0]["acc"])
        print("J_long read with", L, "beats,", t, round(100 * float(np.mean(a)), 2), flush=True)
