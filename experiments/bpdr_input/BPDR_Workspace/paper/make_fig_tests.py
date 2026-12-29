"""Figure of Tests 3 and 4, from saved results only. From bpdr_sts: python ../paper/make_fig_tests.py (with tools and src on the path)"""
import sys; from pathlib import Path
P = Path(__file__).resolve().parent; R = P.parent / "bpdr_sts"; sys.path[:0] = [str(R / "tools"), str(R / "src")]; sys.argv = ["x", "none"]
from version2 import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
BLUE, GREY, INK = "#2a78d6", "#8a8984", "#222222"; plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY, "pdf.fonttype": 42, "text.color": INK})
fig, ax = plt.subplots(1, 2, figsize=(3.45, 2.1), sharey=True, gridspec_kw=dict(wspace=.12, width_ratios=[2, 3]))
for a, t, g, K in ((ax[0], "Test 3", "version2/test_*.json", ("before", "ours", "two")), (ax[1], "Test 4", "version23/test2_*.json", ("before", "ours", "two", "routed"))):
    Q = [json.loads(p.read_text()) for p in sorted((R / "results").glob(g))]; who = np.array([q["name"][:3] for q in Q]); F = {k: np.array([f1(whole(AR(q[k])), AR(q["labels"][0])) for q in Q]) for k in K + ("inside",)}; print(t, len(Q), {k: round(float(v.mean()), 1) for k, v in F.items()})
    if "two" in K: print("  joined/split", {k: np.round(np.mean([split(q[k], AR(q["labels"][0])) for q in Q], 0), 1).tolist() for k in K})
    for w in np.unique(who): a.plot(range(len(K)), [F[k][who == w].mean() for k in K], color=GREY, lw=.8, alpha=.75)
    m = [F[k].mean() for k in K]; a.plot(range(len(K)), m, color=BLUE, lw=2, marker="o", ms=4.5, mec="white", mew=.6)
    for i, v in enumerate(m): a.annotate(f"{v:.1f}", (i, v), textcoords="offset points", xytext=(0, 6), ha="center", color=INK, fontsize=7.5, bbox=dict(fc="white", ec="none", pad=.4, alpha=.8))
    a.set_title(t, fontsize=8); a.set_xticks(range(len(K)), ["0", "1", "1+2", "1+2+3"][: len(K)]); a.set_xlim(-.35, len(K) - .65); a.set_ylim(25, 85)
ax[0].set_ylabel("F1"); fig.supxlabel("Steps used", fontsize=8, y=-.04); fig.savefig(P / "fig_tests.pdf", bbox_inches="tight", pad_inches=.02); fig.savefig(sys.path[0] + "/../results/fig_tests_check.png", dpi=200, bbox_inches="tight")
