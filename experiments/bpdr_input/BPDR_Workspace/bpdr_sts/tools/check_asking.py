"""Does it help to ask only when the models are unsure? python tools/check_asking.py [beat|beat_v2]
Upper limit: a person who is asked gives the true key and beat. Asking the least sure hums is compared with asking the same share at random."""
import json, sys
import numpy as np
import reader_data as RD
tag = sys.argv[1] if len(sys.argv) > 1 else "beat"; rows = json.loads((RD.R / f"results/reader/whole_{tag}.json").read_text())["rows"]; rng = np.random.default_rng(0); out = {}
for kind in ("real", "bad"):
    q = [r for r in rows if r["kind"] == kind]; so = np.array([r["song"] for r in q]); u = np.unique(so); pick = rng.integers(0, len(u), (4000, len(u))); C = np.array([(so == x).sum() for x in u])
    def ci(d): S = np.array([d[so == x].sum() for x in u]); return (100 * np.r_[d.mean(), np.percentile(S[pick].sum(1) / C[pick].sum(1), [2.5, 97.5])]).round(1).tolist()
    al = np.array([r["all"] for r in q]); gain = np.array([r["true_key_beat"] for r in q]) - al; o = {}
    for name, sure in (("key and beat", np.array([r["sure_key"] * r["sure_beat"] for r in q])), ("key", np.array([r["sure_key"] for r in q])), ("beat", np.array([r["sure_beat"] for r in q]))):
        rank = np.argsort(np.argsort(sure, kind="stable")) / len(q); o[name] = {f"{int(100 * s)}%": dict(asked_unsure=round(100 * float((al + gain * (rank < s)).mean()), 1), asked_random=round(100 * float((al + gain * s).mean()), 1), better=ci(gain * ((rank < s) - (rank < s).mean()))) for s in (.1, .2, .3, .5)}
        o[name]["help per asked hum: least sure half, other half"] = [round(100 * float(gain[rank < .5].mean()), 1), round(100 * float(gain[rank >= .5].mean()), 1)]
    out[kind] = o
(RD.R / f"results/reader/asking_{tag}.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    for a, b in v.items(): print(k, a); [print("   ", c, d) for c, d in b.items()]
