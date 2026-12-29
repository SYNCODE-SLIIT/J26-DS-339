"""Check 2b: do more labels help when nothing is made by computer? python tools/bpdr_labels_real.py FOLD | all"""
import torch
from bpdr_gate2 import *
if sys.argv[1] != "all":
    torch.set_num_threads(2); f = int(sys.argv[1]); L, Q = parts(f); O = []
    for share in (.05, .2, 1.):
        n = max(8, int(share * len(L))); M = train(L[:n], f, natural=True); O += [dict(o, share=share) for o in test(M, Q) if o["how"] == "real" and o["kind"] == "normal"]; print(RD.WHO[f], share, n, round(100 * np.mean([o["right"] for o in O if o["share"] == share]), 1), flush=True)
    (OUT / f"labels_real_{f}.json").write_text(json.dumps(O))
else:
    O = [o for p in OUT.glob("labels_real_?.json") for o in json.loads(p.read_text())]; D = {s: {o["k"]: o["right"] for o in O if o["share"] == s} for s in (.05, .2, 1.)}; ks = sorted(D[1.]); so = np.array([k.split("_")[1] for k in ks]); u = np.unique(so); ix = np.random.default_rng(0).integers(0, len(u), (4000, len(u))); C = np.array([(so == x).sum() for x in u]); d = np.array([D[1.][k] - D[.05][k] for k in ks]); res = dict(hums=len(ks), songs=len(u), right={str(s): round(100 * float(np.mean(list(v.values()))), 1) for s, v in D.items()}, rounding=round(100 * float(np.mean([o["plain"] for o in O])), 1), all_minus_5=(100 * np.r_[d.mean(), np.percentile(np.array([d[so == x].sum() for x in u])[ix].sum(1) / C[ix].sum(1), [2.5, 97.5])]).round(1).tolist()); (OUT / "labels_real.json").write_text(json.dumps(res, indent=1)); print("CHECK 2b", res, flush=True)
