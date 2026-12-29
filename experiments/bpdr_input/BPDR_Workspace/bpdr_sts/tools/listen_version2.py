"""Before/after sounds of 2.0 for the owner (local page). python tools/listen_version2.py make PART OF | strong | page"""
import sys, json, time; from pathlib import Path
R = Path(__file__).resolve().parents[1]; O = R / "results/version2_listen"; O.mkdir(exist_ok=True)
import numpy as np, soundfile as sf
B = R / "results/reader_loop"; J = [("Humming", p) for p in sorted((B / "hums").glob("*/input.wav"))[3::13]] + [("Singing", p) for p in sorted((B / "component").glob("*/input.wav"))[2::8]]
if sys.argv[1] == "make":
    sys.path.insert(0, str(R.parent / "component1_v2")); from component1 import prepare, VERSION
    for n, (kind, p) in list(enumerate(J))[int(sys.argv[2])::int(sys.argv[3])]:
        d = O / f"{n:02d}"; d.mkdir(exist_ok=True); x, sr = sf.read(p); sf.write(d / "before.wav", x[: 12 * sr], sr); t = time.time(); r = prepare(d / "before.wav", d); print(n, kind, VERSION, r["handoff_status"], "steadied", len(r.get("steadied", [])), "softened", len(r["changes"]), r["warnings"], round(time.time() - t), "s for", round(r["seconds"]), "s", flush=True)
elif sys.argv[1] == "strong":
    sys.path.insert(0, str(R.parent / "component1_v2")); from voice_page import better as B
    from component1.handover import _load, _to_rate; from component1.clean import clean; from component1.repair import Voice, for_people
    for n in range(len(J)):
        d = O / f"{n:02d}"; r = json.loads((d / "component1_report.json").read_text()); T = np.array(r["private"]["inside_notes"], float); x = _to_rate(*_load(d / "before.wav")); t = time.time(); c, how = clean(x * min(1., .98 / np.abs(x).max()), T); S = np.array([any(abs(q["at"] - a) < .002 for q in r["steadied"]) for a in T[:, 0]]); sf.write(d / "listen.wav", for_people(Voice(c, 22050), c, T, S) if S.any() else c, 22050); y = B.in_tune(c, T); sf.write(d / "strong.wav", y, 22050); q = np.abs(T[:, 2] - np.round(T[:, 2])); print(n + 1, len(T), "notes, moved on average", round(100 * float(q.mean())), "cents, at least 20 cents:", int((q > .2).sum()), "same length", len(x) == len(y), round(time.time() - t, 1), "s", how)
else:
    h = "<!doctype html><html lang=en><meta charset=utf-8><title>Version 2.0: listen</title><style>body{font:18px system-ui;max-width:760px;margin:2rem auto;padding:0 1rem;background:#fff;color:#1b1b1b}section{border-top:1px solid #ccc;padding:1rem 0}audio{width:100%}</style><h1>Which one sounds best?</h1><p>Three sounds each: what was recorded, cleaned with small repairs, and cleaned and clearly in tune. The first one is your own try from today. For each number, note which one you like best and anything that sounds wrong.</p>"
    if (O / "own/idea_clean.wav").is_file(): h += "<section><h2>Your own try (read words, Idea 1)</h2><p>What you recorded</p><audio controls src='own/before.wav'></audio><p>Your recording, only cleaned</p><audio controls src='own/clean.wav'></audio><p>The song as you heard it</p><audio controls src='own/idea_raw.wav'></audio><p>The song now, made from the cleaned voice</p><audio controls src='own/idea_clean.wav'></audio></section>"
    for n, (kind, _) in enumerate(J):
        d = O / f"{n:02d}"
        if not (d / "accepted.wav").is_file(): continue
        r = json.loads((d / "component1_report.json").read_text()); h += f"<section><h2>{n + 1}. {kind}</h2><p>Recorded</p><audio controls src='{d.name}/before.wav'></audio><p>Cleaned, small repairs ({len(r['steadied'])} notes)</p><audio controls src='{d.name}/listen.wav'></audio><p>Cleaned, clearly in tune</p><audio controls src='{d.name}/strong.wav'></audio></section>"
    (O / "listen.html").write_text(h, encoding="utf8"); print(O / "listen.html")
