"""Ceiling, no pass rule: noisy vacuum and clock files, but the method is steered by what 2.3 heard in the CLEAN version of the same file. Practice recordings, made-up noise. python tools/noise_ceiling.py run PART OF | score"""
import json, sys
import bad_input_now as BI
from bad_input_now import *
from pathlib import Path
from unittest import mock
OC = R / "results/noise_ceiling"; OC.mkdir(exist_ok=True); WC = ("vacuum", "clock")
def run2(i, m):
    for w, kind, p in [(w, k, p) for k, p in some() for w in WC][i::m]:
        f = OC / f"{kind}_{p.parent.name}_{w}.json"
        if f.is_file(): continue
        a, b = B / "files" / f"{kind}_{p.parent.name}_clean" / "input.wav", B / "files" / f"{kind}_{p.parent.name}_{w}" / "input.wav"; x, sr = H._load(a); x = H._to_rate(x, sr); heard = H.listen(x * min(1., .98 / np.abs(x).max())); d = OC / "files" / f.stem; d.mkdir(parents=True, exist_ok=True)
        with mock.patch.object(H, "listen", lambda _x: heard): r = H.prepare(b, d)
        f.write_text(json.dumps(dict(kind=kind, name=p.parent.name, way=w, status=r["handoff_status"], after=H.next_reader(H._load(r["accepted_audio"])[0]).tolist() if r["accepted_audio"] else [])))
def score2():
    from reader_ceiling import f1, labels; from steady_check import written; A = lambda v: np.array(v, float).reshape(-1, 3); W = lambda v: np.c_[A(v)[:, :2], np.round(A(v)[:, 2])]
    def lab(q):
        l = [written(q["name"], json.loads((O / "hums" / q["name"] / "row.json").read_text())["labels"])[0]] if q["kind"] == "hum" else [W(l) for l in labels(int(q["name"]), 20.)]; return [z[z[:, 0] < 11.8] for z in l]
    F = lambda N, q: np.mean([f1(W(N), l) for l in lab(q)]) if N else 0.
    for kind in ("hum", "sung"):
        for w in WC:
            Z = [json.loads(p.read_text()) for p in sorted(OC.glob(f"{kind}_*_{w}.json"))]; J = lambda q, w: json.loads((B / f"{kind}_{q['name']}_{w}.json").read_text()); print(f"{kind} {w}: n {len(Z)} | 2.3 on clean {np.mean([F(J(q, 'clean')['after'], q) for q in Z]):.1f} | 2.3 on noisy {np.mean([F(J(q, w)['after'], q) for q in Z]):.1f} | noisy, heard from clean {np.mean([F(q['after'], q) for q in Z]):.1f}")
if __name__ == "__main__": score2() if sys.argv[1] == "score" else run2(int(sys.argv[2]), int(sys.argv[3]))
