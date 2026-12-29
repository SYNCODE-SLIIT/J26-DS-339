"""Which input of our note finder breaks in noise, and does a cleaned copy (for the models only) help? Practice recordings, made-up noise, no pass rule. python tools/noise_ear.py PART OF | score"""
import json, sys
from bad_input_now import *
import torch
from component1.engine import hum_reader as HR, voice_kind
from component1.engine.decomposition import extract_f0_independent as F0
from component1.engine.note_repair import frame_energy_db
from component1.engine.preprocess import preprocess_universal_vocal as pre
from component1.clean import clean
import component1.clean as CL
from unittest import mock
OE = R / "results/noise_ear"; OE.mkdir(exist_ok=True)
def ear(x):
    z = pre(x.astype(np.float32), H.SR, enable_hdemucs=False)[0]; t, f, v = F0(z, H.SR)[:3]; return z, t, f, v
def notes(mel, pit):
    z, t, f, v = mel[0], *pit[1:]; n = min(len(mel[1]), len(t)); X = torch.from_numpy(HR.features(z, H.SR, t, f, v))[None]; db = frame_energy_db(z, H.SR, t)
    with torch.no_grad(): F = H._finders(); P = np.mean([torch.sigmoid(m(X))[0].numpy() for m, _ in F], 0)
    N = HR.with_pitch(HR.to_notes(P[:, 0], P[:, 1], float(np.mean([c for _, c in F]))), t, f, v, db); return [[a["on"], a["off"] - a["on"], a["cents"] / 100 + 69] for a in N]
def strong(x, over=4., floor=-40): 
    with mock.patch.object(CL, "OVER", over), mock.patch.object(CL, "FLOOR", 10 ** (floor / 20)), mock.patch.object(CL, "SHARE", 1.): return clean(x)[0]
def load(p): x, sr = H._load(p); x = H._to_rate(x, sr); return x * min(1., .98 / np.abs(x).max())
def go(i, m):
    torch.set_num_threads(1)
    for kind, p in some()[i::m]:
        c = load(B / "files" / f"{kind}_{p.parent.name}_clean/input.wav"); C = ear(c)
        for w in ("clean", "vacuum", "clock"):
            f = OE / f"{kind}_{p.parent.name}_{w}.json"
            if f.is_file(): continue
            x = load(B / "files" / f"{kind}_{p.parent.name}_{w}/input.wav"); A = ear(x); k = lambda q: max((r := voice_kind.tell(q[0], H.SR, *q[1:])["chance"]), key=r.get) if True else ""
            out = dict(kind=kind, name=p.parent.name, way=w); S = {"as today": A, "cleaned copy": ear(clean(x)[0]), "strong copy": ear(strong(x)), "very strong copy": ear(strong(x, 8., -60))}
            for n, q in S.items(): out[n] = notes(q, q); out[n + " kind"] = k(q)
            if w != "clean": out["pitch line from clean"] = notes(A, C); out["sound from clean"] = notes(C, A)
            f.write_text(json.dumps(out))
def score3():
    from reader_ceiling import f1, labels; from steady_check import written; A = lambda v: np.array(v, float).reshape(-1, 3); W = lambda v: np.c_[A(v)[:, :2], np.round(A(v)[:, 2])]
    def lab(q):
        l = [written(q["name"], json.loads((O / "hums" / q["name"] / "row.json").read_text())["labels"])[0]] if q["kind"] == "hum" else [W(l) for l in labels(int(q["name"]), 20.)]; return [z[z[:, 0] < 11.8] for z in l]
    for kind in ("hum", "sung"):
        for w in ("clean", "vacuum", "clock"):
            Z = [json.loads(p.read_text()) for p in sorted(OE.glob(f"{kind}_*_{w}.json"))]; print(kind, w, len(Z), "|", " | ".join(f"{k} {np.mean([np.mean([f1(W(q[k]), l) for l in lab(q)]) if q[k] else 0 for q in Z]):.1f}" + (f" ({sum(q[k + ' kind'] == 'humming' for q in Z)} h)" if k + " kind" in Z[0] else "") for k in Z[0] if k not in ("kind", "name", "way") and not k.endswith(" kind")))
if __name__ == "__main__": score3() if sys.argv[1] == "score" else go(int(sys.argv[1]), int(sys.argv[2]))
