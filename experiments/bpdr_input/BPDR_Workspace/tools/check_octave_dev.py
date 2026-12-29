"""Development singers only: does folding octave slips help or harm the pitch line and the notes?"""
import json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
W = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(W / "source"), str(W)]
LIM = (0, None)
def job(w):
    import torch; torch.set_num_threads(1)
    from bpdr_input.studio import boundary, evidence as E, octave
    x, _ = E.load_mono(w["wav_path"], max_s=None); a = int(w["offset_s"] * E.SR); x = x[a:a + int(w["duration_s"] * E.SR)]; x = E.normalize(x); T = E.pesto_track(x); d = len(x) / E.SR; H = boundary.extract_boundary_hints(T, x=x, sr=E.SR)
    g = np.loadtxt(W / f"datasets/vocadito/Annotations/F0/{w['parent_source_id']}_f0.csv", delimiter=","); r = np.interp(T["t"] + w["offset_s"], g[:, 0], g[:, 1]); near = g[np.clip(np.searchsorted(g[:, 0], T["t"] + w["offset_s"]), 0, len(g) - 1), 1]; ok = (near > 0) & (r > 0) & T["voiced"]
    A = w["refs"]["A1"]; out = {}
    for L in LIM:
        t, s = octave.fix_octave_slips(T, L); c = 1200 * np.log2(t["f0"][ok] / r[ok]); N = boundary.notes_from_track_with_boundary_hints(t, H, end_s=d, sr=E.SR)

        hit = sum(any(abs(o - n["onset_s"]) <= .05 and abs(p - n["pitch_midi"]) <= .6 for n in N) for o, p in A)
        out[str(L)] = [float((np.abs(c) < 50).mean()), float((np.abs(np.abs(c) - 1200) < 100).mean()), hit / max(1, len(A)), len(N), s]
    return w["person"], out
if __name__ == "__main__":
    from tools.benchmark_studio_vocadito import load_vocadito_windows
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(job, load_vocadito_windows()))
    S = sorted({s for s, _ in R}); res = {str(L): np.mean([np.mean([o[str(L)] for s, o in R if s == p], 0) for p in S], 0).round(4).tolist() for L in LIM}
    worse = sum(o["None"][0] < o["0"][0] - 1e-9 for _, o in R); better = sum(o["None"][0] > o["0"][0] + 1e-9 for _, o in R)
    out = dict(columns=["pitch within 50 cents", "one octave wrong", "notes found (start 50 ms, pitch)", "notes per clip", "seconds changed"], windows=len(R), singers=len(S), by_limit=res, clips_better_worse_at_0_5=[better, worse])
    (W / "results/studio/context/octave_dev.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
