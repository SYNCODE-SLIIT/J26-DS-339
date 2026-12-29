"""How does 2.3 cope with bad recordings today? A look before any change, no pass rule, practice recordings only, made-up conditions (hard_test.spoil). The models know these hums: compare with clean, not with other papers.
python tools/bad_input_now.py run PART OF | score"""
import json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R.parent / "component1_v2"), str(R / "src"), str(R / "tools")]
import component1, component1.handover as H
assert component1.handover.VERSION == "component1-2.3.0"
_keep = {k: v for k, v in sys.modules.items() if k == "component1" or k.startswith("component1.")}
import hard_test as HT
O = R / "results/reader_loop"; B = R / "results/bad_input_now"; B.mkdir(parents=True, exist_ok=True)
WAYS = ["clean", "vacuum", "rain", "clock", "quiet", "too_loud", "telephone", "echo"]
def some():
    by = {}
    for p in sorted((O / "hums").glob("*/input.wav")): by.setdefault(p.parent.name[:3], []).append(p)
    s = sorted((O / "component").glob("*/input.wav"), key=lambda p: int(p.parent.name)); return [("hum", p) for w in sorted(by) for p in by[w][:2]] + [("sung", p) for p in s[3:15:2]]
def run(i, m):
    for w, kind, p in [(w, k, p) for w in WAYS for k, p in some()][i::m]:
        f = B / f"{kind}_{p.parent.name}_{w}.json"
        if f.is_file(): continue
        d = B / "files" / f.stem; d.mkdir(parents=True, exist_ok=True); x, sr = sf.read(p, always_2d=True); y = HT.spoil(x[:, int(np.argmax((x ** 2).mean(0)))], sr, w) if w != "clean" else x[:, int(np.argmax((x ** 2).mean(0)))]
        y = y[: 12 * sr]; y = y if w == "quiet" or np.abs(y).max() <= 1 else y / np.abs(y).max(); sf.write(d / "input.wav", y, sr, subtype="PCM_16"); t = time.time()
        try: r = H.prepare(d / "input.wav", d)
        except Exception as e: r = dict(handoff_status="CRASH", message=repr(e), accepted_audio=None)
        raw, _ = H._load(d / "input.wav"); raw = H._to_rate(raw, sr); f.write_text(json.dumps(dict(kind=kind, name=p.parent.name, way=w, status=r["handoff_status"], message=r["message"], warnings=r.get("warnings"), voice=r.get("voice_kind"), s=time.time() - t, raw=H.next_reader(raw).tolist(), after=H.next_reader(H._load(r["accepted_audio"])[0]).tolist() if r["accepted_audio"] else None, ours=(r.get("private") or {}).get("inside_notes"))))
def score():
    from reader_ceiling import f1, labels; from steady_check import written
    Q = [json.loads(f.read_text()) for f in sorted(B.glob("*.json"))]; A = lambda v: np.array(v, float).reshape(-1, 3); W = lambda v: np.c_[A(v)[:, :2], np.round(A(v)[:, 2])]
    def lab(q):
        l = [written(q["name"], json.loads((O / "hums" / q["name"] / "row.json").read_text())["labels"])[0]] if q["kind"] == "hum" else [W(l) for l in labels(int(q["name"]), 20.)]
        return [z[z[:, 0] < 11.8] for z in l]
    print("condition | raw, after 2.3, our inside notes | sent back or failed | called")
    for kind in ("hum", "sung"):
        print(kind)
        for w in WAYS:
            Z = [q for q in Q if q["way"] == w and q["kind"] == kind]
            if not Z: continue
            g = lambda k: np.mean([np.mean([f1(W(q[k]), l) for l in lab(q)]) if q[k] else 0. for q in Z]); print(f"  {w:10s} n {len(Z):2d} raw {g('raw'):5.1f} after {g('after'):5.1f} inside {g('ours'):5.1f} | {sum(q['after'] is None for q in Z)} { {q['message'] for q in Z if q['after'] is None} or ''} | {[q['voice'] for q in Z].count('humming') if Z else 0} humming | {np.median([q['s'] for q in Z]):.0f} s")
if __name__ == "__main__": score() if sys.argv[1] == "score" else run(int(sys.argv[2]), int(sys.argv[3]))
