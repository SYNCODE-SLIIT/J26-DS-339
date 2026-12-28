"""R10: longer context in the first stage, whole songs for the Transformer, 256 beats for the BiLSTM.
python -m p5a.r10_report            after `auto test R10 J_full BiLSTM_long`; compares with the saved R06 models
python -m p5a.r10_report check      runs the same code on R06 models only
Decision rule fixed before training: J_full+BiLSTM_long against R06 J_long+BiLSTM, validation interval above 0, test not worse."""
import json
import pickle
import sys

import numpy as np

from .auto import AUTO, GROUP, evals
from .config import RUNS
from .metrics import bootstrap, song_stats, summarize

CHECK = "check" in sys.argv
A, B = (("R06", "J_ft"), ("R06", "BiLSTM")) if CHECK else (("R10", "J_full"), ("R10", "BiLSTM_long"))
OLD = [("R06", "J_long"), ("R06", "BiLSTM")]
G = GROUP.numpy()
E = evals()
P = {k: pickle.loads((AUTO / k[0] / f"avg_{k[1]}.pkl").read_bytes()) for k in dict.fromkeys([A, B, *OLD])}
MIX = {"old mix": OLD, "new mix": [A, B], "new Transformer": [A], "old Transformer": [OLD[0]], "new BiLSTM": [B], "old BiLSTM": [OLD[1]],
       "new Transformer + old BiLSTM": [A, OLD[1]], "old Transformer + new BiLSTM": [OLD[0], B], "all four": [A, B, *OLD]}
out = {}
for s in ("val", "test", "val_melkey", "test_melkey"):
    S = {}
    print("==", s)
    for name, ks in MIX.items():
        st, share, order = [], [], np.zeros(3)
        fn = np.zeros((4, 2))
        for i, e in enumerate(E[s]):
            q, m, y = sum(P[k][s][i] for k in ks) / len(ks), e["eval"], e["y"]
            p = q.argmax(-1)
            st.append(song_stats(p, y, m, np.log(q + 1e-12)))
            share.append(np.bincount(p[m]).max() / m.sum())
            f = np.stack([q[:, G == g].sum(1) for g in range(4)], 1).argmax(1)
            for g in range(4):
                fn[g] += [(f[m & (y >= 0)] == g)[G[y[m]] == g].sum(), (G[y[m]] == g).sum()]
        S[name] = [x[0] for x in st]
        r = summarize(*zip(*st))
        out[f"{name}|{s}"] = d = dict(acc=r["acc"], root=r["root"], func_summed=fn[:, 0].sum() / fn[:, 1].sum(), recall_T_PD_D=(fn[:3, 0] / fn[:3, 1]).tolist(),
                                      one_chord_songs=float(np.mean(np.array(share) > .5)), chords_per_song=r["uniq"], change_f1=r["change_f1"], nll=r["nll"])
        lo, hi = bootstrap(S[name], S["old mix"])
        d["minus_old_mix"] = [d["acc"] - out[f"old mix|{s}"]["acc"], lo, hi]
        print(f"{name:30s}", {k: np.round(100 * np.array(v), 2).tolist() if k not in ("chords_per_song", "nll") else round(v, 2) for k, v in d.items()})
    true = [np.bincount(e["y"][e["eval"]]).max() / e["eval"].sum() for e in E[s]]
    print("true songs with one chord on over half the beats", round(100 * float(np.mean(np.array(true) > .5)), 1), "| true chords per song", round(summarize(S["old mix"])["uniq_true"], 2))
    for a, b in (("new Transformer", "old Transformer"), ("new BiLSTM", "old BiLSTM")):
        v = [out[f"{a}|{s}"]["acc"] - out[f"{b}|{s}"]["acc"], *bootstrap(S[a], S[b])]
        out[f"{a} - {b}|{s}"] = v
        print(a, "-", b, np.round(100 * np.array(v), 2))
if not CHECK:
    (RUNS / "auto/R10/report.json").write_text(json.dumps(out, indent=1))
