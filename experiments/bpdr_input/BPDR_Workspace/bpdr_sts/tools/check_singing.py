"""Does the Hum Reader also work for SINGING? 40 sung phrases of Vocadito (never used in training) against today's rules. python tools/check_singing.py
Notes: labels by two people; the better match of the two is counted, for both methods. Key: worked out from the labels, so it is an estimate."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2] / "datasets/vocadito"

def one(p):
    import torch; torch.set_num_threads(1)
    from bpdr_sts.full_speed import full_speed; full_speed()
    import serve_review as S; from bpdr_sts import reader_app as A, one_tune_data as D; from bpdr_sts.hum_tune import hum_notes, read_hum, HumError; from bpdr_sts.note_repair import frame_energy_db; from check_note_finding import f1
    n = p.stem.split("_")[-1]; T = []
    for a in ("A1", "A2"):
        q = next(ROOT.rglob(f"vocadito_{n}_notes{a}.csv")); z = np.loadtxt(q, delimiter=",", ndmin=2); T.append((z[:, 0], 69 + 12 * np.log2(z[:, 1] / 440), z[:, 2]))
    x, sr, t, f, v = S._load_voice(p, "sing"); db = frame_energy_db(x, sr, t); R = A.load(); o = dict(n=int(n)); true = [D.tune_key(np.round(m).astype(int), d) for _, m, d in T]
    for k, N in (("rules", hum_notes(t, f, v, db)), ("model", R.notes(x, sr, t, f, v, db))):
        on = np.array([a["on"] for a in N]); c = np.array([69 + a["cents"] / 100 for a in N]); g = R.judge(N)
        try: r = read_hum(N); rk = (r["key_pc"], int(r["mode"] == "minor"))
        except HumError: rk = (-1, 0)
        jk = (g["keys"][0]["key_pc"], int(g["keys"][0]["mode"] == "minor")); o[k] = dict(count=len(N) / np.mean([len(z[0]) for z in T]), start=max(f1(q[0], 0 * q[0], on, 0 * on, .05)[2] for q in T), note=max(f1(q[0], np.round(q[1]), on, np.round(c), .05, True)[2] for q in T), key_rules=float(any(rk == tuple(map(int, k)) for k in true)), key_judge=float(any(jk == tuple(map(int, k)) for k in true)), sure=g["keys"][0]["chance"])
    return o

if __name__ == "__main__":
    P = sorted(p for p in ROOT.rglob("vocadito_*.wav"))
    with ProcessPoolExecutor(4) as e: O = list(e.map(one, P))
    (Path(__file__).resolve().parents[1] / "results/reader/singing.json").write_text(json.dumps(O, default=float)); i = np.random.default_rng(0).integers(0, len(O), (4000, len(O)))
    for k in ("count", "start", "note", "key_rules", "key_judge"):
        a, b = (np.array([o[m][k] for o in O]) * 100 for m in ("rules", "model")); d = b - a; print(k, len(O), "rules' notes", a.mean().round(1), "model's notes", b.mean().round(1), "difference", np.r_[d.mean(), np.percentile(d[i].mean(1), [2.5, 97.5])].round(1))
    for m in ("rules", "model"): s = np.array([o[m]["sure"] >= .7 for o in O]); y = np.array([o[m]["key_judge"] for o in O]); print("key judge sure,", m, "notes:", s.sum(), "right", y[s].mean().round(2) if s.any() else "")
