"""Paired intervals for the FROZEN note-repair setting. Adds intervals only: no setting is chosen from this output.

python tools/note_repair_intervals.py -> results/note_repair/intervals.json
M02 (evaluation, 90 clips, all scenarios): clip bootstrap; says nothing about other singers.
F01-F05, M01 (development, every 3rd clip): point values per person.
"""
import glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from note_repair_eval import H, ROOT, SCEN, one
from bpdr_sts.note_repair import RepairConfig

def cell(q, rng):
    """q: per clip [n, right_before, right_after, good_before, broken]"""
    q = np.array(q, float); w = q[rng.integers(0, len(q), (4000, len(q)))].sum(1); s = q.sum(0)
    ch = (w[:, 2] - w[:, 1]) / w[:, 0]; br = w[:, 4] / np.maximum(w[:, 3], 1)
    ci = lambda x: [round(float(z), 4) for z in np.percentile(x, [2.5, 97.5])]
    return dict(clips=len(q), notes=int(s[0]), before=round(s[1] / s[0], 4), after=round(s[2] / s[0], 4), change=round((s[2] - s[1]) / s[0], 4),
                change_ci95=ci(ch), good_notes_broken=round(s[4] / max(s[3], 1), 4), broken_ci95=ci(br))

if __name__ == "__main__":
    ks = sorted(os.path.basename(p)[:-8] for p in glob.glob(str(H / "analysis/*.ref.npz")))
    ev = [k for k in ks if k[:3] == "M02"]; dv = [k for k in ks if k[:3] in ("F01", "F02", "F03", "F04", "F05", "M01")][::3]
    cfg = {"context": RepairConfig()}
    jobs = [(k, cfg, list(SCEN)) for k in ev] + [(k, cfg, ["as_recorded"]) for k in dv]
    with ProcessPoolExecutor(4) as ex: out = list(ex.map(one, jobs, chunksize=2))
    G = {}
    for r in out:
        base = {x[2]: x for x in r if x[3] == "unchanged"}
        for p, kept, s, m, n, right, _, g0, broke in r:
            if m != "unchanged": G.setdefault((p, s, m), []).append([n, base[s][5], right, g0, broke])
    rng = np.random.default_rng(339); res = {f"{p}|{s}|{m}": cell(q, rng) for (p, s, m), q in sorted(G.items())}
    (ROOT / "results/note_repair/intervals.json").write_text(json.dumps(dict(unit="clip bootstrap within one person, 4000 resamples, seed 339",
        config=asdict(cfg["context"]), roles={"M02": "evaluation", "others": "development, every 3rd clip"}, cells=res), indent=1))
    for k, v in res.items(): print(k.ljust(34), v["before"], v["after"], v["change"], v["change_ci95"], "broken", v["good_notes_broken"], v["broken_ci95"], v["clips"])
