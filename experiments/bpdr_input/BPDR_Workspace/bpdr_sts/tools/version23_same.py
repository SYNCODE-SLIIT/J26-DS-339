"""Is the shipped 2.3 the tested method? python tools/version23_same.py check | hums PART OF | owner"""
import sys, json, time, tempfile, hashlib
from version23 import *
sys.path.insert(0, str(R.parent / "component1_v2")); [sys.modules.pop(k) for k in list(sys.modules) if k == "component1" or k.startswith("component1.")]
import component1.handover as N3, soundfile as sf
def final():
    out = []
    for s in range(3): M = C2.Chooser(); M.load_state_dict(torch.load(C2.O16 / f"final_{s}.pt", weights_only=True)); out.append(M.eval())
    return out
if sys.argv[1] == "check":                          # one real hum through the training program's own code, kept for the unit test
    from component1.engine.note_chooser import choose as ship
    Ms = final(); bad = 0
    for n, p in enumerate(sorted(O13.glob("gate_*.json"))[:25]):
        q = json.loads(p.read_text()); z = np.load(RD.OUT / f"{q['name']}.npz"); T = AR(q["inside"]); a, k = choose(T, facts_of(dict(q, kind="gate"), None), Ms, 0.); b, j, _ = ship(T, z["t"], z["f"], z["v"], z["e"]); bad += not np.allclose(a, b, atol=1e-5)
        if n == 0 or k > 3: np.savez(C2.O16 / "check_final.npz", T=T, t=z["t"], f=z["f"], v=z["v"], e=z["e"], out=a)
    print("hums where the shipped chooser differs from the training program:", bad, "of 25")
elif sys.argv[1] == "hums":
    torch.set_num_threads(1); i, m = int(sys.argv[2]), int(sys.argv[3])
    for p in sorted(O13.glob("gate_*.json"))[::10][i::m]:
        q = json.loads(p.read_text()); l = written(q["name"], q["labels"][0])[0]; l = l[l[:, 0] < 9.8]; x, sr = H._load(L.audio(q["name"])); x = H._to_rate(x, sr)[: 10 * H.SR]
        with tempfile.TemporaryDirectory() as d: sf.write(d + "/a.wav", x * min(1., .98 / np.abs(x).max()), H.SR); t = time.time(); r = N3.prepare(d + "/a.wav", d + "/o"); t = time.time() - t; Q = r["private"]; A = AR(Q["inside_notes"]); S_ = A.copy(); S_[:, 2] = Q["sung_pitch"]; print(q["name"], r["handoff_status"], r["voice_kind"], "chosen", Q["notes_chosen"], "| own notes sung/meant", round(f1(whole(S_), l), 1), round(f1(whole(A), l), 1), "| next part before/after", round(f1(AR(Q["read_before"]), l), 1), round(f1(AR(Q["read_after"]), l), 1), f"| {t:.0f} s", r["warnings"], flush=True)
else:
    for d in sorted((R.parent / "component1_v2/recordings").iterdir()):
        if (d / "current.wav").is_file() and (d / "accepted.wav").is_file():
            with tempfile.TemporaryDirectory() as o: r = N3.prepare(d / "current.wav", o); print(d.name, "before:", json.loads((d / "component1_report.json").read_text())["version"], "| now", r["voice_kind"], r["handoff_status"], r.get("private", {}).get("notes_chosen"), "| same accepted sound:", r["accepted_audio"] and hashlib.sha256((d / "accepted.wav").read_bytes()).hexdigest() == r["accepted_sha256"])
