"""Second blind listening test: whole unfamiliar test songs, real / safe / loop 1 / structured in random order.  python -m p5a.listen2 [FOLDER]
Songs are drawn at random from test songs that suit it (rules in `usable`), without the six of the first test. Writes suggestions_2/."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from . import listen, suggest as sg
from .auto import AUTO, ROOT
from .listen import excerpt, render, sheet
from .loopfit import LCFG, three
from .structure import SCFG, structured
from .suggest import load, moves

N = 5
PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Listening test 2</title>
<style>body{font:16px system-ui;max-width:680px;margin:2rem auto;padding:0 1rem;line-height:1.45}audio{width:100%;margin:.3rem 0}.v{margin:1rem 0;padding-top:.6rem;border-top:1px solid #ccc}label{margin-right:1rem;white-space:nowrap}textarea{width:100%;box-sizing:border-box;font:inherit}button{font:inherit;padding:.4rem 1rem}</style>
<h1>Listening test 2</h1>
<p>Each song has one sung melody with four different chord progressions (A to D). These are whole songs. If time is short, listen to one verse and one chorus, but use the same part for all four versions.</p>
<p><b>How to rate:</b> 1 = clashes with the melody, 3 = acceptable, 5 = sounds like a real song. Use the same scale for every song.</p>
BODY
<h2>Your ratings</h2><p>They are saved in this browser. Copy them when you finish.</p><textarea id="out" rows="14" readonly></textarea><p><button id="copy">Copy ratings</button> <span id="msg" role="status"></span></p>
<script>
const K="p5a-listening-2",d=JSON.parse(localStorage.getItem(K)||"{}"),out=document.getElementById("out");
function show(){const L=[];document.querySelectorAll("section").forEach(s=>{const n=s.dataset.n,r=[],c=[];for(const v of "ABCD"){r.push(v+(d[n+v]||"-"));if(d[n+v+"t"])c.push("  "+v+": "+d[n+v+"t"])}L.push("Song "+n+": "+r.join(" "),...c)});out.value=L.join("\\n");localStorage.setItem(K,JSON.stringify(d))}
document.querySelectorAll("input").forEach(i=>{if(i.type=="radio"){i.checked=d[i.name]==i.value;i.onchange=()=>{d[i.name]=i.value;show()}}else{i.value=d[i.name]||"";i.oninput=()=>{d[i.name]=i.value;show()}}});
document.querySelectorAll("audio").forEach(a=>a.onplay=()=>document.querySelectorAll("audio").forEach(b=>{if(b!==a)b.pause()}));
document.getElementById("copy").onclick=async()=>{const m=document.getElementById("msg");try{await navigator.clipboard.writeText(out.value);m.textContent="Copied."}catch{out.select();m.textContent="Press Cmd+C to copy."}};show();
</script></html>"""


def usable(e, s):
    """4/4 throughout, 2 to 4.5 minutes, at least 80% scored beats, 97% with a known chord."""
    sec = len(e["y"]) * 60 / float(np.clip(s["stats"]["bpm"], 50, 200))
    return (np.array(s["meter"]) == 4).all() and 120 <= sec <= 270 and e["eval"].mean() >= .8 and (e["y"] >= 0).mean() >= .97


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "suggestions_2"
    (out / "audio").mkdir(parents=True, exist_ok=True)
    W = sg.W = moves()
    S = pickle.loads((AUTO / "songs.pkl").read_bytes())
    Q, E = load("test", True)
    c, g = json.loads(LCFG.read_text()), json.loads(SCFG.read_text())["structured"]
    first = [i for i in np.random.default_rng(2026).permutation(len(E)) if excerpt(E[i], S[E[i]["id"]])][:6]  # songs of the first test
    pool = [i for i in range(len(E)) if i not in first and usable(E[i], S[E[i]["id"]])]
    rng = np.random.default_rng(2028)
    key, md, body = {}, ["# Listening test 2: chord sheets", "", "Do not read before rating. Test songs, never used for training. Key found from the singing alone.", ""], []
    for num, i in enumerate(rng.permutation(pool)[:N], 1):
        q, e, s = Q[i], E[i], S[E[i]["id"]]
        y, pos, on = e["y"], e["pos"], e["y"] >= 0
        t = int(on.argmax())
        shift = int((s["chord_abs"][t] // 7 - y[t] // 7) % 12)
        P = three(q, pos, *c, W)
        V = {"real": y, "safe": P[0], "loop 1": P[1], "structured": structured(q, e["X"], pos, *g)}
        V = {k: np.where(on, v, -1) for k, v in V.items()}  # silent where the real song has no chord
        n = s["notes"][s["src"] == 0].astype(float)
        n[:, :2] = np.clip(n[:, :2], 0, len(y))
        beat = 60 / float(np.clip(s["stats"]["bpm"], 50, 200))
        md += [f"## Song {num}: {s['title']} ({s['artist']})", "", *(f"- **{k}** ({(v == y)[e['eval']].mean():.0%} exact): {sheet(v, pos, shift)}" for k, v in V.items()), ""]
        rows = [f"<section data-n='{num}'><h2>Song {num}</h2><p><b>Melody only</b> (do not rate)<audio controls preload='none' src='audio/song{num}_melody.m4a'></audio></p>"]
        render(n, y, pos, beat, out / f"audio/song{num}_melody.m4a", melody_only=True)
        for L, k in zip("ABCD", rng.permutation(list(V))):
            render(n, np.where(on, (V[k] + 7 * shift) % 84, -1), pos, beat, out / f"audio/song{num}_{L}.m4a")
            key[f"song{num}_{L}"] = str(k)
            rate = "".join(f"<label><input type='radio' name='{num}{L}' value='{r}'> {r}</label>" for r in range(1, 6))
            rows.append(f"<div class='v'><b>{L}</b><audio controls preload='none' src='audio/song{num}_{L}.m4a'></audio><div role='radiogroup' aria-label='Song {num} {L}'>{rate}</div><input type='text' name='{num}{L}t' placeholder='Comment (optional)' aria-label='Comment on song {num} {L}' style='width:100%;box-sizing:border-box;margin-top:.4rem;font:inherit'></div>")
        body.append("".join(rows) + "</section>")
        print("song", num, "beats", len(y), "seconds", round(len(y) * beat), "scored", round(float(e["eval"].mean()), 2), flush=True)
    print("songs to draw from", len(pool))
    (out / "chord_sheets.md").write_text("\n".join(md))
    (out / "answer_key.json").write_text(json.dumps(key, indent=1))
    (out / "listening_test.html").write_text(PAGE.replace("BODY", "".join(body)))
