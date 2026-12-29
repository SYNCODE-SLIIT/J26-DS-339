"""The built 2.4 (silence first, then the loop) on the building half and on practice, and a plain volume gate as the simple rival. python tools/quiet_built.py run PART OF | score"""
import sys; import quiet_gaps as G; from quiet_gaps import *
B = OUT / "built"; B.mkdir(exist_ok=True)
def gate(x, down=30.):
    """the simple rival: quieter than 30 dB below the loud parts is made silent; no pitch, no notes, same padding"""
    n = int(.01 * H.SR); L = np.sqrt(np.convolve(x ** 2, np.ones(2 * n) / (2 * n), "same")[::n] + 1e-12); v = L > np.percentile(L, 95) * 10 ** (-down / 20); return G.mute(x, np.arange(len(L)) * n / H.SR, v, .12, .08)
def run(i, m):
    for kind, name, src, acc in G.jobs()[i::m]:
        f = B / f"{kind}_{name}.json"
        if f.is_file(): continue
        x = H._to_rate(*H._load(src)); x = x * min(1., .98 / np.abs(x).max()); o = dict(kind=kind, name=name, gate=H.next_reader(gate(x)).tolist())
        for n in ("sung", "") if kind == "imit" else ("",): r = H.prepare(src, B / "files" / f"{kind}_{name}{n}", notes=n, sure=True); o["built_" + (n or "now")] = H.next_reader(H._load(r["accepted_audio"])[0]).tolist() if r["accepted_audio"] else None; o["pauses"] = r.get("pauses"); o["kind_" + (n or "now")] = r["voice_kind"]
        f.write_text(json.dumps(o))
def score():
    Z = {(q["kind"], q["name"]): q for q in (json.loads(p.read_text()) for p in B.glob("*.json"))}; W = {(q["kind"], q["name"]): q for q in (json.loads(p.read_text()) for p in G.O.glob("*.json"))}; k = lambda q: ("imit", f"{q['who']}_{q['trial']}")
    Q = [dict(q, wide=W[k(q)]["wide"], raw_wide=W[k(q)]["raw_wide"], gate=Z[k(q)]["gate"], s=Z[k(q)]["built_sung"], n=Z[k(q)]["built_now"]) for q in load("dev") if k(q) in Z]; show(Q, dict(raw="untouched", gate="plain volume gate", raw_wide="untouched, silent", two="2.0", three="2.3", wide="2.0, silent after", s="2.0, silent first", n="2.3, silent first (2.4)"))
    from reader_ceiling import f1 as F, labels; from steady_check import written; r = lambda T: np.c_[np.array(T, float).reshape(-1, 3)[:, :2], np.round(np.array(T, float).reshape(-1, 3)[:, 2])]
    for kind in ("sung", "hum"):
        S = []
        for (a, n), q in Z.items():
            if a == kind: name = n[len(a) + 1:-6]; l = [written(name, json.loads((R / "results/reader_loop/hums" / name / "row.json").read_text())["labels"])[0]] if a == "hum" else [r(z) for z in labels(int(name), 20.)]; S.append([np.mean([F(r(t), z[z[:, 0] < 11.8]) for z in l]) for t in (q["gate"], W[a, n]["two"], W[a, n]["wide"], q["built_now"] or [])])
        S = np.array(S); print(kind, len(S), "| plain gate, 2.3, silent after, 2.4:", S.mean(0).round(1), "| 2.4 worse by over 3 in", int((S[:, 3] < S[:, 1] - 3).sum()), "better by over 3 in", int((S[:, 3] > S[:, 1] + 3).sum()))
    print("silence taken back in", sum(not q["pauses"]["kept"] for q in Z.values() if q.get("pauses")), "of", len(Z))
if __name__ == "__main__": score() if sys.argv[1] == "score" else run(int(sys.argv[2]), int(sys.argv[3]))
