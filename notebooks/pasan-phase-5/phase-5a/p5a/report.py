"""Tables and charts for the notebooks. Reads saved runs; trains nothing."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGS, RUNS
from .metrics import bootstrap

BLUE, ORANGE, INK, SOFT, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK,
                     "axes.edgecolor": "#c2c2c2", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titlesize": 11, "figure.dpi": 110})
METRICS = ["acc", "root", "func", "macro_f1", "change_f1", "change_f1_random", "nll", "uniq"]


def runs():
    R = {p.stem: json.loads(p.read_text()) for p in RUNS.glob("*.json") if p.stem != "TEST"}
    return {k: v for k, v in R.items() if "extra" in v}


def on_new(j):
    """Result on the new-data validation songs (their gap-fill version for models trained with gap-fill)."""
    return j if j["config"]["data"] in ("vocal", "fill") else j["extra"]["vocal"]


def table(names, ref="base", R=None):
    R = R or runs()
    rows = []
    for n in names:
        j = on_new(R[n])
        lo, hi = bootstrap(j["songs"], on_new(R[ref])["songs"])
        rows.append(dict(run=n, windows=R[n]["result"]["windows"], best_epoch=R[n]["result"]["epoch"],
                         **{m: j["result"][m] for m in METRICS}, **{f"vs {ref}": f"[{lo:+.3f}, {hi:+.3f}]"}))
    return pd.DataFrame(rows).set_index("run").round(3)


def seeds(names, R=None, get=on_new):
    R = R or runs()
    rows = {}
    for n in names:
        a = [get(R[x])["result"]["acc"] for x in (n, f"{n}@s1", f"{n}@s2") if x in R]
        rows[n] = dict(mean=np.mean(a), sd=np.std(a, ddof=1), low=min(a), high=max(a), seeds=len(a))
    return pd.DataFrame(rows).T


def bars(values, title, name, ref=None, errors=None, highlight=()):
    """Horizontal bars of accuracy (%). `ref` is a (label, value) reference line."""
    k, v = list(values), np.array(list(values.values())) * 100
    fig, ax = plt.subplots(figsize=(7.5, 0.36 * len(k) + 1.1))
    ax.barh(k, v, height=0.62, color=[ORANGE if x in highlight else BLUE for x in k])
    top = v.copy()
    if errors is not None:
        e = np.array(errors) * 100
        ax.hlines(range(len(k)), e[:, 0], e[:, 1], color=INK, lw=1.2)
        top = np.maximum(v, e[:, 1])
    for i, (x, t) in enumerate(zip(v, top)):
        ax.text(t + 0.4, i, f"{x:.1f}", va="center", fontsize=9)
    if ref:
        ax.axvline(ref[1] * 100, color=SOFT, lw=1, ls="--")
        ax.text(ref[1] * 100 + 0.3, -0.75, ref[0], fontsize=8, color=SOFT)
    ax.invert_yaxis()
    ax.set_xlim(0, top.max() * 1.12)
    ax.set_xlabel("Beats with the exact chord, %")
    ax.set_title(title, pad=16)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(FIGS / f"{name}.png", dpi=160)
    return fig
