"""Checks of the clean component on PRACTICE recordings (rules in PLAN.md, COMPONENT 1 AS A PRODUCT).  python tools/check_component1.py run PART OF | score"""
import json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R.parent / "component1"), str(R / "src"), str(R / "tools")]
O = R / "results/reader_loop"; C = R / "results/component1_check"; C.mkdir(parents=True, exist_ok=True)
import component1, hard_test as HT
WAYS = ["clean", "vacuum", "rain", "clock", "quiet", "too_loud", "telephone", "echo", "first_5s"]
def singers(): return sorted((O / "component").glob("*/input.wav"), key=lambda p: int(p.parent.name))
def hums(): return sorted((O / "hums").glob("*/input.wav"))
def some():
    by = {}
    for p in hums(): by.setdefault(p.parent.name[:3], []).append(p)
    return [("hum", p) for w in sorted(by) for p in by[w][:2]] + [("sung", p) for p in singers()[3:15:2]]
def jobs(): return [("same", k, p, "clean") for k, q in (("sung", singers()), ("hum", hums())) for p in q] + [("hard", k, p, w) for w in WAYS for k, p in some()]
def run(i, m):
    for what, kind, p, way in jobs()[i::m]:
        f = C / f"{what}_{kind}_{p.parent.name}_{way}.json"
        if f.is_file(): continue
        d = C / "files" / f.stem; d.mkdir(parents=True, exist_ok=True); src = p; t = time.time()
        if what == "hard": x, sr = sf.read(p, always_2d=True); y = HT.spoil(x[:, int(np.argmax((x ** 2).mean(0)))], sr, way); y = y if way == "quiet" or np.abs(y).max() <= 1 else y / np.abs(y).max(); src = d / "input.wav"; sf.write(src, y, sr, subtype="PCM_16")
        try: r = component1.prepare(src, d)
        except Exception as e: r = dict(handoff_status="CRASH", message=repr(e), accepted_audio=None)
        q = dict(what=what, kind=kind, name=p.parent.name, way=way, status=r["handoff_status"], message=r["message"], warnings=r.get("warnings"), s=round(time.time() - t, 1), read=[(r.get("private") or {}).get(w) for w in ("read_before", "read_after")])
        if r["accepted_audio"]: a, b = sf.info(src), sf.info(r["accepted_audio"]); q["length_ok"] = abs(a.frames / a.samplerate - b.frames / b.samplerate) <= 1 / 22050 and b.samplerate == 22050
        if what == "same": old = json.loads((p.parent / "component1_report.json").read_text()); q["same"] = r.get("accepted_sha256") == old.get("accepted_sha256")
        f.write_text(json.dumps(q))
def score():
    from reader_ceiling import f1, labels
    Q = [json.loads(f.read_text()) for f in sorted(C.glob("*.json"))]; S = [q for q in Q if q["what"] == "same"]; print("same sound as version 1.0:", sum(q["same"] for q in S), "of", len(S), [(q["name"], q["message"]) for q in S if not q["same"]][:6])
    lab = lambda q: [np.array(json.loads((O / "hums" / q["name"] / "row.json").read_text())["labels"]).reshape(-1, 3)] if q["kind"] == "hum" else [np.c_[l[:, :2], np.round(l[:, 2])] for l in labels(int(q["name"]), 20.)]
    print("all crash-free:", all(q["status"] != "CRASH" for q in Q), "| all lengths right:", all(q.get("length_ok", True) for q in Q), "| slowest", max(q["s"] for q in Q), "s, middle", np.median([q["s"] for q in Q]), "s")
    for w in WAYS:
        both = []
        for kind in ("hum", "sung"):
            Z = [q for q in Q if q["what"] == "hard" and q["way"] == w and q["kind"] == kind]; ok = [q for q in Z if q["read"][0] is not None]; cut = 4.9 if w == "first_5s" else 20.; g = lambda a, L: np.mean([f1(np.array(a).reshape(-1, 3), l[l[:, 0] < cut]) for l in L]); d = np.array([[g(q["read"][0], lab(q)), g(q["read"][1], lab(q))] for q in ok]).reshape(-1, 2); both.append(d); print(f"{w:10s} {kind:4s} n {len(Z):2d} sent back {sum(q['status'] == 'RERECORD_REQUIRED' for q in Z)} before {d[:, 0].mean():5.1f} after {d[:, 1].mean():5.1f} change {(d[:, 1] - d[:, 0]).mean():+5.1f}", {q["message"] for q in Z if q["status"] in ("RERECORD_REQUIRED", "CRASH", "TECHNICAL_FAILURE")} or "")
        d = np.concatenate(both); c = (d[:, 1] - d[:, 0]).mean(); print(f"{w:10s} ALL  n {len(d):2d} change {c:+5.1f}", "PASS" if c >= -1 else "FAIL")
if __name__ == "__main__": run(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "run" else score()
