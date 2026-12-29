"""(Practice hums.) A small page to hear whether the component's change can be noticed. Half of the pairs are the same sound twice (honesty check).
python tools/make_ear_check.py   ->  results/ear_check/index.html (open it by double click)"""
import json, random, shutil
from pathlib import Path
import soundfile as sf
R = Path(__file__).resolve().parents[1]; C = R / "results/reader_loop/hums"; O = R / "results/ear_check"; O.mkdir(parents=True, exist_ok=True); rng = random.Random(26)
Q = sorted(((json.loads(p.read_text())["part_changed"], p.parent) for p in C.glob("*/component1_report.json") if json.loads(p.read_text()).get("changes")), reverse=True, key=lambda q: q[0]); pick = [Q[i][1] for i in (0, 1, 3, len(Q) // 2, len(Q) // 2 + 1, len(Q) - 3)]; T = [(p, k) for p in pick for k in ("changed", "same")]; rng.shuffle(T); key = []
for i, (p, k) in enumerate(T):
    import numpy as np
    from scipy.signal import resample_poly
    y, sr = sf.read(p / "accepted.wav"); x, s0 = sf.read(p / "input.wav", always_2d=True); x = x[:, int(np.argmax((x ** 2).mean(0)))]
    from math import gcd
    g = gcd(s0, sr); x = resample_poly(x, sr // g, s0 // g)[: len(y)]; x = x * min(1., .98 / np.abs(x).max()); n = 10 * sr; a, b = (x, y) if k == "changed" else (x, x); flip = k == "changed" and rng.random() < .5; a, b = (b, a) if flip else (a, b); sf.write(O / f"{i}a.wav", a[:n], sr); sf.write(O / f"{i}b.wav", b[:n], sr); key.append(dict(pair=i, clip=p.name, kind=k, changed_is="A" if flip else "B" if k == "changed" else "none"))
(O / "key.json").write_text(json.dumps(key, indent=1))
rows = "".join(f"<fieldset data-i={i}><legend>Pair {i + 1} of {len(T)}</legend><p>A <audio controls preload=none src={i}a.wav></audio></p><p>B <audio controls preload=none src={i}b.wav></audio></p><div>" + "".join(f"<label><input type=radio name=p{i} value={v}> {t}</label>" for v, t in (("same", "They sound the same"), ("A", "A sounds better"), ("B", "B sounds better"), ("different", "Different, but both fine"))) + "</div></fieldset>" for i in range(len(T)))
(O / "index.html").write_text(f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width"><title>Can you hear a change?</title><style>body{{font:18px/1.5 system-ui;max-width:640px;margin:2rem auto;padding:0 1rem}}fieldset{{margin:1.2rem 0;border:1px solid #999;border-radius:8px}}label{{display:block;padding:.35rem 0}}audio{{vertical-align:middle;max-width:85%}}button{{font:inherit;padding:.6rem 1.2rem}}</style>
<h1>Can you hear a change?</h1><p>Use headphones. Listen to A and B, then choose one answer. Some pairs are exactly the same sound twice.</p>{rows}<button id=s>Save my answers</button> <span id=m role=status></span>
<script>s.onclick=()=>{{const f=[...document.querySelectorAll('fieldset')].map(e=>({{pair:+e.dataset.i,answer:(e.querySelector(':checked')||{{}}).value||null}}));const left=f.filter(q=>!q.answer).length;if(left){{m.textContent=left+' pairs still need an answer.';return}}const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({{saved:new Date().toISOString(),answers:f}})],{{type:'application/json'}}));a.download='ear_check_answers.json';a.click();m.textContent='Saved in your Downloads folder.'}}</script></html>""", encoding="utf-8"); print(len(T), "pairs", O / "index.html")
