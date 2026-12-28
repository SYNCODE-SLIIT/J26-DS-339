"""Tables for the autorun notebooks. Reads runs/auto/<run>/scores.json; trains nothing."""
import json
import sys

import numpy as np
import pandas as pd

from .config import ROOT, RUNS
from .metrics import bootstrap

COLS = ["acc", "acc_firm", "root", "func", "credit", "macro_f1", "change_f1", "change_f1_random", "nll"]


def load(run):
    return json.loads((RUNS / f"auto/{run}/scores.json").read_text())


def seeds(R, name, split):
    return [R[k] for k in sorted(R) if k.endswith(f"|{split}") and k.split("|")[0].split("@")[0] == name]


def table(R, split, names):
    rows = {}
    for n in names:
        r = seeds(R, n, split)
        rows[n] = {**{c: np.mean([x["result"].get(c, np.nan) for x in r]) for c in COLS},
                   "acc_low": min(x["result"]["acc"] for x in r), "acc_high": max(x["result"]["acc"] for x in r), "seeds": len(r)}
    return pd.DataFrame(rows).T.round(3)


def diff(Ra, a, Rb, b, split):
    """Mean accuracy difference a-b and its 95% song-resampled interval, pooling seeds within each song."""
    pool = lambda R, n: [{k: sum(s[k] for s in t) / len(t) for k in ("hit", "n")} for t in zip(*[x["songs"] for x in seeds(R, n, split)])]
    A, B = pool(Ra, a), pool(Rb, b)
    m = lambda P: sum(s["hit"] for s in P) / sum(s["n"] for s in P)
    lo, hi = bootstrap(A, B)
    return dict(diff=m(A) - m(B), low=lo, high=hi)


def diffs(pairs, R, splits=("val", "test")):
    return pd.DataFrame({f"{a} - {b} ({s})": diff(R, a, R, b, s) for a, b in pairs for s in splits}).T.round(4)


def notebook(run, names, pairs, note, title=None):
    """`title` names the notebook when a run reuses another run's data (R05 is stored under R04)."""
    title = title or run
    import nbformat
    from nbclient import NotebookClient
    M, K = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    cells = [M(f"# Autorun {title}\n{note}"),
             K(f"import json\nfrom p5a.auto_report import *\nfrom p5a.config import DATA\nR = load({run!r}); names = {names!r}\npd.Series(json.loads((DATA / 'auto/{run}/info.json').read_text())['windows']).to_frame('windows')"),
             M("## Validation (used for every decision)"), K("table(R, 'val', ['majority', 'hmm'] + names)"),
             M("## Fixed test songs (reported only)"), K("table(R, 'test', ['majority', 'hmm'] + names)"),
             M("## Differences in accuracy\n95% intervals from resampling songs; seeds are pooled."), K(f"diffs({pairs!r}, R)"),
             M("## Checks: melody-only key and shuffled melody (test accuracy)"),
             K("pd.DataFrame({n: {k: np.mean([x['result']['acc'] for x in seeds(R, n, s)]) for k, s in (('normal', 'test'), ('melody-only key', 'test_melkey'), ('shuffled melody', 'test_shuffled'))} for n in names}).T.round(3)")]
    nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    NotebookClient(nb, timeout=300, resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.write(nb, ROOT / f"auto_notebooks/{title}.ipynb")
    for c in nb.cells:
        for o in c.get("outputs", []):
            print(o.get("data", {}).get("text/plain", ""), "\n")
