"""Figures of the paper, from saved results only (nothing is run again). From bpdr_sts, with PYTHONPATH="src;tools": python ../paper/make_figures.py"""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
P = Path(__file__).resolve().parent; R = P.parent / "bpdr_sts"; BLUE, GREY, INK = "#2a78d6", "#8a8984", "#222222"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY, "pdf.fonttype": 42, "text.color": INK})


def example(name="sung_19", seconds=3.6):
    """One development recording (Vocadito 19, a singer the finder never trained on): the part with the most starts brought within 50 ms"""
    import sys; sys.path.insert(0, str(R.parent / "component1"))
    from component1.handover import SR, errors, gain
    r = json.loads((R / f"results/component1_check/files/same_{name}_clean/component1_report.json").read_text(encoding="utf-8")); q = r["private"]; T, a, b = (np.array(q[k], float).reshape(-1, 3) for k in ("inside_notes", "read_before", "read_after"))
    k = np.zeros(len(T))
    for c in r["changes"]: i = int(np.argmin(np.abs(T[:, 0] - c["at"]))); k[i] = -c["softer_db"] / 18 if c["side"] == "before" else c["softer_db"] / 12
    e0, e1 = errors(a, T), errors(b, T); fixed = (np.abs(e0) > .05) & (np.abs(e1) <= .05); t0 = max(np.arange(0, r["seconds"] - seconds, .1), key=lambda s: (fixed & (T[:, 0] > s + .2) & (T[:, 0] < s + seconds - .2)).sum())
    n = int(r["seconds"] * SR); g = 20 * np.log10(gain(k, T[:, 0], n)); t = np.arange(n) / SR; f = np.array([np.nan if v is None else 69 + 12 * np.log2(v / 440) for v in r["chart"]["f0_hz"]]); tf = np.array(r["chart"]["times"])
    fig, ax = plt.subplots(2, 1, figsize=(3.45, 2.75), sharex=True, gridspec_kw=dict(height_ratios=[2.3, 1], hspace=.12)); w = (tf >= t0) & (tf <= t0 + seconds); lo, hi = np.nanmin(f[w]) - 1.5, np.nanmax(f[w]) + 4.2
    ax[0].plot(tf - t0, f, color=GREY, lw=1.1)
    for i, (s, _, _) in enumerate(T):
        if t0 < s < t0 + seconds:
            ax[0].axvline(s - t0, color=INK, lw=.6, ls=":"); ax[1].axvline(s - t0, color=INK, lw=.6, ls=":")
            for e, y, m, c in ((e0, hi - 1.0, "o", GREY), (e1, hi - 2.3, "D", BLUE)):
                if abs(e[i]) < 1: ax[0].plot(s + e[i] - t0, y, m, ms=4, color=c, mec="white", mew=.5)
    ax[0].plot([], [], "o", ms=4, color=GREY, label="reader's start, before"); ax[0].plot([], [], "D", ms=4, color=BLUE, label="after shaping"); ax[0].plot([], [], ":", color=INK, lw=.8, label="internal start")
    ax[0].legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=3, frameon=False, fontsize=6.8, handletextpad=.3, columnspacing=.9); ax[0].set_ylim(lo, hi); ax[0].set_ylabel("Pitch (MIDI)")
    s = slice(int(t0 * SR), int((t0 + seconds) * SR), 40); ax[1].fill_between(t[s] - t0, g[s], 0, color=BLUE, alpha=.25, lw=0); ax[1].plot(t[s] - t0, g[s], color=BLUE, lw=1); ax[1].set_ylim(-19, 1); ax[1].set_yticks([-18, -9, 0]); ax[1].set_ylabel("Gain (dB)"); ax[1].set_xlabel("Time (s)"); ax[1].set_xlim(0, seconds)
    fig.align_ylabels(ax); fig.savefig(P / "fig_example.pdf", bbox_inches="tight", pad_inches=.02); print("example", name, "from", round(float(t0), 1), "s, starts repaired in view", int((fixed & (T[:, 0] > t0) & (T[:, 0] < t0 + seconds)).sum()))


def gains():
    """Change over the untouched recording in the two locked tests, with the declared goal"""
    h = json.loads((R / "results/component1_hum_test/result.json").read_text())["MAIN"]; s = json.loads((R / "results/component1_song_test/result.json").read_text())["extended_4"]
    rows = [("Shaping", "component", "component"), ("Single pass", "no loop", "one fixed change, no loop"), ("Shuffled edits", "wrong places", "same changes, wrong places"), ("Half window,\nno shaping", "(half window, as it is)", "(his reader with half the window, recording as it is)")]
    fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.75), sharey=True, sharex=True, gridspec_kw=dict(wspace=.08))
    for a, d, j, t in ((ax[0], h, 1, "Humming"), (ax[1], s, 2, "Singing")):
        for y, r in enumerate(rows):
            v = d[r[j]]; c = BLUE if y == 0 else GREY; a.plot(v["range"], [-y, -y], color=c, lw=1.6, solid_capstyle="round"); a.plot(v["gain"], -y, "o", ms=5, color=c, mec="white", mew=.6); a.text(max(v["range"][1] + .7, 5.7 if j == 2 else 0), -y, f"{v['gain']:+.1f}", va="center", fontsize=7)
        a.axvline(0, color=INK, lw=.6); a.axvline(5, color=INK, lw=.7, ls="--"); a.set_title(t, fontsize=8); a.set_xlim(-3, 22); a.set_ylim(-3.6, .6); a.set_yticks([-i for i in range(4)], [r[0] for r in rows]); a.tick_params(axis="y", length=0); a.set_xticks([0, 5, 10, 15]); a.spines["left"].set_visible(False)
    fig.supxlabel("Change in F1 (points)", fontsize=8, y=-.1); fig.savefig(P / "fig_gains.pdf", bbox_inches="tight", pad_inches=.02)


if __name__ == "__main__": example(); gains()
