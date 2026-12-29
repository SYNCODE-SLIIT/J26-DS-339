"""Gate 1: how much do wrong note edges cost the app's own reading? python tools/bpdr_gate1.py"""
import bpdr_frames as B
from bpdr_frames import *
from bpdr_sts import reader_app as A
from bpdr_sts.hum_tune import HumError, read_hum
R = A.load(); dev = RD.songs("dev"); rows = [r for r in TK.prepare() if r["k"].split("_")[1] in dev]; res = {}; S = collections.defaultdict(list); so = []
rows = [rows[i] for i in rng_of("pick").permutation(len(rows))[:110]]
for r in rows:
    z = load(r["k"]); T = z["T"]; so.append(r["k"].split("_")[1])
    for how in ("real", "bad"):
        f = z["f"] * 2 ** (spread(T, z["t"], mistakes(T, how, rng_of(r["k"], how))) / 1200); on, off = [n["on"] for n in r["notes"]], [n["off"] for n in r["notes"]]
        for kind in ("true",) + KINDS:
            E = [list(x) for x in T[:, :2]] if kind == "true" else edges(on, off, kind, rng_of(r["k"], kind)); N = H.with_pitch(E, z["t"], f, z["v"], z["e"]); p = np.full(len(z["t"]), np.nan)
            try:
                g = R.judge(N); q = read_hum(N, key_hint=(g["keys"][0]["key_pc"], g["keys"][0]["mode"]), beat_hint=(g["beats"][0]["tempo_bpm"], g["beats"][0]["first_beat_s"]))["versions"]["song"]
                for n, m in zip(N, q): p[(z["t"] >= n["on"]) & (z["t"] < n["off"])] = m["midi"]
            except (HumError, ValueError, IndexError): pass
            S[how, kind].append(right(T, z["t"], p))
so = np.array(so); u = np.unique(so); ix = np.random.default_rng(0).integers(0, len(u), (4000, len(u))); C = np.array([(so == x).sum() for x in u])
def ci(d): d = np.asarray(d); return (100 * np.r_[d.mean(), np.percentile(np.array([d[so == x].sum() for x in u])[ix].sum(1) / C[ix].sum(1), [2.5, 97.5])]).round(1).tolist()
for how in ("real", "bad"):
    n = np.array(S[how, "normal"]); w = np.mean([S[how, k] for k in KINDS[1:]], 0); res[how] = dict(right={k: round(100 * float(np.mean(S[how, k])), 1) for k in ("true",) + KINDS}, wrong_edges_cost=ci(n - w), true_edges_gain=ci(np.array(S[how, "true"]) - n)); print(how, res[how])
print(len(rows), "hums", len(u), "songs"); OUT.mkdir(parents=True, exist_ok=True); (OUT / "gate1.json").write_text(json.dumps(res, indent=1))
