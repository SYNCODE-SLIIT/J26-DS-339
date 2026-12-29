"""Today's app against the strict correct notes, build singers. python tools/race_report.py"""
from race_strict import *
R = [json.loads(p.read_text()) for p in sorted((OUT / "parts").glob("*.json"))]; Q = [r for r in R if r["cost"] < .9 * r["next"]]; reads = {o["q"]: o for s in SPLIT["build"] for o in json.loads((OUT / f"read_{s}.json").read_text())}; out = []
for r in Q:
    c, T, t = (np.array(r[k], float) for k in ("sung", "true", "t")); seg = np.array(r["seg"]); ok = np.isfinite(T); off = []; got = []; a = reads[r["q"]]; app = hold(t, a["on"], a["off"], a["app"]) if len(a["on"]) else np.full(len(t), np.nan); pl = hold(t, a["on"], a["off"], np.round(np.array(a["semis"]) + tuning(np.array(a["semis"])))) if len(a["on"]) else app; A, P = right(app[ok], T[ok]), right(pl[ok], T[ok])
    for q in np.unique(seg):
        k = (seg == q) & ok
        if k.sum() >= 2: off.append(abs(np.median(c[k] - T[k]))); got.append(np.isfinite(app[k]).mean() > .5)
    starts = [t[seg == q][0] for q in np.unique(seg)[1:]]; near = [min(abs(np.array(a["on"]) - s)) < .15 if len(a["on"]) else False for s in starts]
    out.append(dict(q=r["q"], s=r["s"], app=A.mean(), plain=P.mean(), edges=r["right"]["edges"], step=r["right"]["step"], silent=1 - np.isfinite(app[ok]).mean(), off=float(np.median(off)), off50=np.mean(np.array(off) > .5), off100=np.mean(np.array(off) > 1), notes=len(off), found=len(a["on"]), starts=np.mean(near), broken=(P & ~A).sum() / max(1, P.sum()), fixed=(A & ~P).sum() / max(1, (~P).sum())))
f = lambda S, k: round(100 * float(np.mean([x[k] for x in S])), 1); print(len(Q), "of", len(R), "recordings with a sure tune")
for n, S in [("all", out)] + [(s, [x for x in out if x["s"] == s]) for s in SPLIT["build"]]:
    if S: print(n, "n", len(S), "| app", f(S, "app"), "plain", f(S, "plain"), "every step", f(S, "step"), "right edges", f(S, "edges"), "| no note", f(S, "silent"), "note starts found", f(S, "starts"), "| off cents", f(S, "off"), ">50c", f(S, "off50"), ">100c", f(S, "off100"), "| breaks", f(S, "broken"), "fixes", f(S, "fixed"))
W = {k: round(100 * float(np.mean([r["wrong"][k] for r in Q])), 1) for k in ("app", "plain", "step", "edges")}; print("same scores against wrong songs", W)
for a, b in (("edges", "app"), ("edges", "plain"), ("app", "plain"), ("step", "app")):
    d = np.array([np.mean([x[a] - x[b] for x in out if x["s"] == s]) for s in SPLIT["build"] if any(x["s"] == s for x in out)]); print(a, "minus", b, (100 * d).round(1), "| 6 singers can show about", round(100 * 3.5 * d.std(ddof=1) / 6 ** .5, 1), "points")
(OUT / "report.json").write_text(json.dumps([{k: (v if isinstance(v, str) else float(v)) for k, v in x.items()} for x in out], indent=1))
