"""What holds the score back? The component's own loop given the TRUE notes instead of our finder's (practice recordings, a ceiling and not a result).
python tools/true_notes_limit.py run PART OF | score"""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R.parent / "component1"), str(R / "src"), str(R / "tools")]
O = R / "results/reader_loop"; C = R / "results/true_notes_limit"; C.mkdir(parents=True, exist_ok=True)
import component1.handover as H
from reader_ceiling import f1, labels
HELD = None
def jobs(): return [("hum", p.parent) for p in sorted((O / "hums").glob("*/row.json"))] + [("sung", p.parent) for p in sorted((O / "component").glob("*/input.wav"), key=lambda p: int(p.parent.name))]
def true(kind, d): return [np.array(json.loads((d / "row.json").read_text())["labels"], float).reshape(-1, 3)] if kind == "hum" else [np.c_[l[:, :2], np.round(l[:, 2])] for l in labels(int(d.name), 20.)]
def run(i, m):
    for kind, d in jobs()[i::m]:
        f = C / f"{kind}_{d.name}.json"
        if f.is_file(): continue
        x, sr = H._load(d / "input.wav"); x = H._to_rate(x, sr); x = x * min(1., .98 / np.abs(x).max()); L = true(kind, d); y, k, a, b = H.shape(x, L[0], H.next_reader); s = json.loads((R / "results/component1_check/files" / f"same_{kind}_{d.name}_clean" / "component1_report.json").read_text())["private"]
        f.write_text(json.dumps(dict(kind=kind, name=d.name, labels=[l.tolist() for l in L], before=a.tolist(), true=b.tolist(), ours=s["read_after"], inside=s["inside_notes"])))
def left(a, L):
    """share of true notes: right / right pitch, start 50-250 ms off / one to two semitones off near the start / nothing near; and extra notes read per true note"""
    n = np.zeros(4)
    for s, _, q in L:
        g = a[np.abs(a[:, 0] - s) < .25] if len(a) else a; same = g[g[:, 2] == q] if len(g) else g; n[0 if len(same) and np.abs(same[:, 0] - s).min() <= .05 else 1 if len(same) else 2 if len(g) else 3] += 1
    return np.r_[n / len(L) * 100, len(a) / len(L)]
def score():
    Q = [json.loads(p.read_text()) for p in sorted(C.glob("*.json"))]; ar = lambda v: np.array(v, float).reshape(-1, 3)
    from better_search import held
    for kind, new in (("hum", None), ("sung", None), ("sung", True), ("sung", False)):
        Z = [q for q in Q if q["kind"] == kind and (new is None or held(q["name"]) == new)]; print(f"\n{kind}{'' if new is None else ', singers the finder never trained on' if new else ', singers it trained on'}, {len(Z)} recordings" + (" (true-notes column scored on the OTHER person's labels)" if kind == "sung" else " (true-notes column uses the same labels to steer and to score)"))
        for k in ("before", "ours", "true", "inside"):
            sc, le = [], []
            for q in Z:
                a = ar(q[k]); a = np.c_[a[:, :2], np.round(a[:, 2])]; L = [ar(l) for l in (q["labels"][1:] if kind == "sung" else q["labels"])]; sc.append(np.mean([f1(a, l) for l in L])); le.append(np.mean([left(a, l) for l in L], 0))
            v = np.mean(le, 0); print(f"  {dict(before='reader, untouched', ours='reader, our repair', true='reader, true notes', inside='our own notes')[k]:20s} score {np.mean(sc):5.1f} | right {v[0]:4.0f}% start off {v[1]:4.0f}% pitch off {v[2]:4.0f}% missing {v[3]:4.0f}% | notes read per true note {v[4]:.2f}")
if __name__ == "__main__": run(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "run" else score()
