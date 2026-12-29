"""Development singers only: could the RQ2a test (10 held-out singers) show a benefit if there is one? Never reads held-out audio."""
import csv, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
W = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(W / "source"), str(W)]
from tools.run_rq2a_key_question import M, OUT, job, ref_key, vocadito_ref
if __name__ == "__main__":
    from tools.benchmark_studio_vocadito import load_vocadito_windows
    meta = {r["track_id"]: r["singer_id"] for r in csv.DictReader(open(W / "datasets/vocadito/vocadito_metadata.csv"))}; tr = {w["person"] for w in load_vocadito_windows()}; J = []
    for t, s in meta.items():
        if s in tr:
            h = vocadito_ref(f"vocadito_{t}"); k, mg = ref_key(h); J.append((f"vocadito_{t}", s, k, bool(mg >= .05 and M.key_posterior(h, 1.0)["best_class"] == k)))
    with ProcessPoolExecutor(4) as ex: R = [r for q in ex.map(job, J) for r in q if not r["skipped"]]
    out = dict(schema="rq2a_power_dev/0.1", note="training-role singers; simulated answers"); rng = np.random.default_rng(339)
    for name, Q in (("clear_key", [r for r in R if r["clear"]]), ("all_tracks", R)):
        S = sorted({r["singer"] for r in Q}); m = lambda k: np.array([np.mean([r[k] - r["guess"] for r in Q if r["singer"] == s]) for s in S]); o = dict(windows=len(Q), singers=len(S), asked=round(float(np.mean([r["asked"] for r in Q])), 3), guess_right=round(float(np.mean([r["guess_right"] for r in Q])), 3))
        for arm in ("ask_unsure", "ask_unsure_perfect", "always_ask_perfect", "key_given"):
            d = m(arm); n = 10 if name == "clear_key" else 15; hit = 0
            for _ in range(1000):
                v = rng.choice(d, n); hit += np.percentile(v[rng.integers(0, n, (1000, n))].mean(1), 2.5) > 0
            o[arm] = dict(mean_gain=round(float(d.mean()), 4), chance_to_show_it=hit / 1000)
        out[name] = o
    (OUT / "rq2a_power_dev.json").write_text(json.dumps(out, indent=1), "utf-8"); print(json.dumps(out, indent=1))
