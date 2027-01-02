"""Third blind listening test: does the version with more chord changes sound better than the safe one?
python -m p5a.listen3 candidates          20 test songs in random order -> suggestions_3/melody_check.html, Pasan marks each melody by ear
python -m p5a.listen3 build 1 3 4 ...     the candidates marked good, first 8 in order -> suggestions_3/listening_test_3.html, one file to send
python -m p5a.listen3 score FILE ...      text files with the ratings that listeners copied

Versions: real, safe, new (`more_changes_no_tempo`). Songs and versions come in another order for every listener.
Fixed before anyone listened: new beats safe if the average difference is above 0 with its whole 95% interval (listeners and songs both redrawn)
and at least 5 listeners other than Pasan rated. A song counts for a listener only if all three versions were rated and each was heard for 20 s or more.
Real against new is reported too, also without the songs a listener knew. Pasan's ratings are shown apart: he knows the method and chose the melodies."""
import base64
import csv
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

from . import suggest as sg
from .auto import AUTO, ROOT
from .config import RUNS
from .listen import excerpt, render, sheet
from .listen2 import usable
from .melody_check import SIGNS, ranks
from .structure import SCFG, structured
from .suggest import load, moves
from .tempo_structure import cost

OUT, SHOWN, N, MIN_SEC = ROOT / "suggestions_3", 20, 8, 20
STYLE = """<style>:root{color-scheme:light dark}body{font:16px system-ui;max-width:680px;margin:2rem auto;padding:0 1rem;line-height:1.45}audio{width:100%;margin:.3rem 0}section{margin:2.5rem 0}.v{margin:1rem 0;padding-top:.6rem;border-top:1px solid #8886}label{margin-right:1rem;white-space:nowrap}input[type=text],textarea{width:100%;box-sizing:border-box;font:inherit;margin-top:.4rem}button{font:inherit;padding:.4rem 1rem}.bar{position:sticky;top:0;background:Canvas;padding:.6rem 0;border-bottom:1px solid #8886;z-index:1}</style>"""
COPY = """document.getElementById("copy").onclick=async()=>{const m=document.getElementById("msg");try{await navigator.clipboard.writeText(out.value);m.textContent="Copied."}catch{out.select();m.textContent="Press Cmd+C or Ctrl+C to copy."}};"""
CHECK = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Melody check for listening test 3</title>""" + STYLE + """
<h1>Melody check for listening test 3</h1>
<p>Melodies only, no chords. For each song, is the melody good enough to judge chords on? A few small mistakes are fine. Listen to about 30 seconds, including a chorus if you can find one.</p>
<p>Go in order. <b>You can stop once 8 are good.</b></p>
<p class="bar" id="count" role="status"></p>
BODY
<h2>Your choices</h2><p>They are saved in this browser. Copy them and paste them in the chat.</p><textarea id="out" rows="4" readonly></textarea><p><button id="copy">Copy choices</button> <span id="msg" role="status"></span></p>
<script>
const M=DATA,K="p5a-melody-check-3",d=JSON.parse(localStorage.getItem(K)||"{}"),out=document.getElementById("out");
function show(){const g=v=>Object.keys(d).filter(k=>d[k]==v).map(Number).sort((a,b)=>a-b).join(" ")||"none",n=Object.values(d).filter(v=>v=="good").length;out.value="Good: "+g("good")+"\\nBad: "+g("bad")+"\\nKnow it: "+g("know");document.getElementById("count").textContent=n<8?n+" of 8 good so far":n+" good. That is enough, you can copy your choices.";localStorage.setItem(K,JSON.stringify(d))}
document.querySelectorAll("input").forEach(i=>{i.checked=d[i.name]==i.value;i.onchange=()=>{d[i.name]=i.value;show()}});
const url=b=>URL.createObjectURL(new Blob([Uint8Array.from(atob(b),c=>c.charCodeAt(0))],{type:"audio/mp4"}));
const A=[...document.querySelectorAll("audio")];A.forEach((a,i)=>{a.src=url(M[i]);a.addEventListener("loadedmetadata",()=>{a.currentTime=+a.dataset.s},{once:true});a.onplay=()=>A.forEach(b=>{if(b!==a)b.pause()})});
""" + COPY + """show();
</script></html>"""
PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Listening test 3</title>""" + STYLE + """
<h1>Chord listening test</h1>
<p>There are 8 songs. Each has one sung melody, played by a computer, with three different chord progressions: X, Y and Z. Please use headphones or good speakers. It takes about 30 minutes, and you can take breaks.</p>
<p><b>How to listen:</b> play at least one minute of each version, and the same part for all three. If you switch to another version while one is playing, it continues from the same moment.</p>
<p><b>How to rate the chords:</b> 1 = clashes with the melody, 3 = acceptable, 5 = sounds like a real song. Use the same scale for every song. Rate the chords, not the sound or the melody.</p>
<p><label for="who">Your nickname or initials</label><input type="text" id="who" name="who" maxlength="20"></p>
<p>Do you play an instrument, sing, or make music? <label><input type="radio" name="music" value="yes"> Yes</label><label><input type="radio" name="music" value="no"> No</label></p>
<p class="bar" id="count" role="status"></p>
<div id="songs"></div>
<h2>Send your ratings</h2><p>Your ratings are saved only in this browser. When you finish, copy them and send them back to the person who gave you this page.</p><textarea id="out" rows="12" readonly aria-label="Your ratings"></textarea><p><button id="copy">Copy ratings</button> <span id="msg" role="status"></span></p>
<script>
const T=DATA,K="p5a-listening-3-TESTID",d=JSON.parse(localStorage.getItem(K)||"{}"),out=document.getElementById("out"),box=document.getElementById("songs");
const mix=a=>{a=[...a];for(let i=a.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a};
if(!d.order){d.order=mix(T.map(s=>s.n));d.v={};T.forEach(s=>d.v[s.n]=mix("ABC").join(""));d.heard={}}
const url=b=>URL.createObjectURL(new Blob([Uint8Array.from(atob(b),c=>c.charCodeAt(0))],{type:"audio/mp4"}));
d.order.forEach((n,k)=>{const s=T.find(s=>s.n==n),e=document.createElement("section");
let h="<h2>Song "+(k+1)+"</h2><p>Melody only (do not rate)<audio controls data-k='M'></audio></p>";
[...d.v[n]].forEach((L,i)=>{const X="XYZ"[i];h+="<div class='v'><b>"+X+"</b><audio controls data-k='"+L+"'></audio><div role='radiogroup' aria-label='Song "+(k+1)+" version "+X+"'>"+[1,2,3,4,5].map(r=>"<label><input type='radio' name='"+n+L+"' value='"+r+"'> "+r+"</label>").join("")+"</div></div>"});
h+="<p>Do you know this song? <label><input type='radio' name='"+n+"know' value='yes'> Yes</label><label><input type='radio' name='"+n+"know' value='no'> No</label></p><input type='text' name='"+n+"text' placeholder='Comment (optional)' aria-label='Comment on song "+(k+1)+"'>";
e.innerHTML=h;box.append(e);const A=[...e.querySelectorAll("audio")];
A.forEach(a=>{const L=a.dataset.k,id=n+L;let t=null;a.src=url(s.audio[L]);
a.addEventListener("loadedmetadata",()=>{a.currentTime=s.start},{once:true});
a.onplay=()=>{const b=A.find(b=>b!==a&&!b.paused);if(b)a.currentTime=b.currentTime;document.querySelectorAll("audio").forEach(b=>{if(b!==a)b.pause()});t=null};
a.onpause=()=>{t=null;if(A.every(b=>b.paused))A.forEach(b=>{if(b!==a)b.currentTime=a.currentTime});show()};
a.ontimeupdate=()=>{if(!a.paused){const c=a.currentTime;if(t!==null&&c>t&&c-t<1.5)d.heard[id]=(d.heard[id]||0)+c-t;t=c}}})});
function show(){let done=0;const L=["Listening test 3 TESTID | listener: "+(d.who||"-").replace(/\\|/g," ")+" | music: "+(d.music||"-")];
T.forEach(s=>{const n=s.n;if([..."ABC"].every(v=>d[n+v]))done++;L.push("Song "+n+": "+[..."ABC"].map(v=>v+(d[n+v]||"-")).join(" ")+" | heard "+[..."ABC"].map(v=>v+Math.round(d.heard[n+v]||0)).join(" ")+" | know "+(d[n+"know"]||"-")+" | place "+(d.order.indexOf(n)+1)+" "+d.v[n]+" | "+(d[n+"text"]||""))});
out.value=L.join("\\n");document.getElementById("count").textContent=done+" of "+T.length+" songs rated";localStorage.setItem(K,JSON.stringify(d))}
document.querySelectorAll("input").forEach(i=>{if(i.type=="radio"){i.checked=d[i.name]==i.value;i.onchange=()=>{d[i.name]=i.value;show()}}else{i.value=d[i.name]||"";i.oninput=()=>{d[i.name]=i.value;show()}}});
""" + COPY + """show();
</script></html>"""


def data():
    S = pickle.loads((AUTO / "songs.pkl").read_bytes())
    return S, *load("test", True)


def melody(e, s):
    """Sung notes in beats, seconds per beat, and where to start playing: one bar before the first note."""
    n = s["notes"][s["src"] == 0].astype(float)
    n[:, :2] = np.clip(n[:, :2], 0, len(e["y"]))
    beat = 60 / float(np.clip(s["stats"]["bpm"], 50, 200))
    return n, beat, round(max(n[:, 0].min() - 4, 0) * beat, 1)


def encoded(n, chords, pos, beat, melody_only=False):
    """The sound as text, so that a page is one file that plays anywhere."""
    f = OUT / "part.m4a"
    render(n, chords, pos, beat, f, melody_only, rate=32000)
    b = f.read_bytes()
    f.unlink()
    return base64.b64encode(b).decode()


def candidates():
    """Test songs not used in tests 1 and 2 that fit `usable`, have no rap / rough / hardly sung tag and a melody rated better than
    the average extracted song. One per artist, random order. The rules look at the melody only, never at how well a version did."""
    S, Q, E = data()
    R = [r for r in csv.DictReader((RUNS / "auto/melody_check_songs.csv").open()) if r["disagree"]]
    bad = dict(zip([r["id"] for r in R], ranks(np.mean([ranks([float(r[k]) for r in R]) for k in SIGNS], 0))))
    tag = {r["id"] for r in R if "True" in (r["rap"], r["rough"], r["low"])}
    first = [i for i in np.random.default_rng(2026).permutation(len(E)) if excerpt(E[i], S[E[i]["id"]])][:6]
    pool = [i for i in range(len(E)) if i not in first and usable(E[i], S[E[i]["id"]])]
    pool = [i for i in pool if i not in np.random.default_rng(2028).permutation(pool)[:5]]
    pool = [i for i in pool if bad.get(E[i]["id"], 1) < .5 and E[i]["id"] not in tag]
    pick, seen = [], set()
    for i in np.random.default_rng(2029).permutation(pool):
        a = S[E[i]["id"]]["artist"]
        if a not in seen and len(pick) < SHOWN:
            seen.add(a), pick.append(i)
    OUT.mkdir(parents=True, exist_ok=True)
    body, sound = [], []
    for k, i in enumerate(pick, 1):
        e, s = E[i], S[E[i]["id"]]
        n, beat, start = melody(e, s)
        sound.append(encoded(n, e["y"], e["pos"], beat, True))
        o = "".join(f"<label><input type='radio' name='{k}' value='{v}'> {t}</label>" for v, t in (("good", "Good"), ("bad", "Bad"), ("know", "I know this song")))
        body.append(f"<section><h2>{k}</h2><audio controls data-s='{start}'></audio><div role='radiogroup' aria-label='Melody {k}'>{o}</div></section>")
    (OUT / "melody_check.html").write_text(CHECK.replace("BODY", "".join(body)).replace("DATA", json.dumps(sound), 1))
    (OUT / "candidates.json").write_text(json.dumps([dict(n=k, id=E[i]["id"], title=S[E[i]["id"]]["title"], artist=S[E[i]["id"]]["artist"], genre=S[E[i]["id"]]["primary_genre"]) for k, i in enumerate(pick, 1)], indent=1, ensure_ascii=False))
    print("songs to draw from", len(pool), "| shown", len(pick))


def build(good, out=OUT):
    good = sorted(good)[:N]
    assert len(good) == N, f"{N} good melodies are needed"
    S, Q, E = data()
    sg.W = moves()
    g = json.loads(SCFG.read_text())["more_changes_no_tempo"]
    at, C = {e["id"]: i for i, e in enumerate(E)}, {c["n"]: c for c in json.loads((OUT / "candidates.json").read_text())}
    rng, key, page = np.random.default_rng(2030), {}, []
    md = ["# Listening test 3: chord sheets", "", "Do not read before rating. Test songs, never used for training. Key found from the singing alone.", ""]
    for num, k in enumerate(good, 1):
        q, e, s = Q[at[C[k]["id"]]], E[at[C[k]["id"]]], S[C[k]["id"]]
        y, pos, on = e["y"], e["pos"], e["y"] >= 0
        t = int(on.argmax())
        shift = int((s["chord_abs"][t] // 7 - y[t] // 7) % 12)
        V = {"real": y, "safe": q.argmax(1), "new": structured(q, e["X"], pos, *g[:5], cost(float(s["stats"]["bpm"]), *g[5:]))}
        V = {k: np.where(on, v, -1) for k, v in V.items()}  # silent where the real song has no chord
        n, beat, start = melody(e, s)
        md += [f"## Song {num}: {s['title']} ({s['artist']})", "", *(f"- **{k}** ({(v == y)[e['eval']].mean():.0%} exact): {sheet(v, pos, shift)}" for k, v in V.items()), ""]
        audio = {}
        for L, v in zip("MABC", [None, *rng.permutation(list(V))]):
            audio[L] = encoded(n, y if v is None else np.where(on, (V[v] + 7 * shift) % 84, -1), pos, beat, v is None)
            if v is not None:
                key[f"song{num}_{L}"] = str(v)
        page.append(dict(n=num, start=start, audio=audio))
        ch = {k: round(4 * float((v[1:] != v[:-1])[on[1:]].mean()), 2) for k, v in V.items()}
        print("song", num, "candidate", k, "seconds", round(len(y) * beat), "changes per bar", ch, "new = safe on", f"{(V['new'] == V['safe'])[on].mean():.0%}", flush=True)
    test = "-".join(map(str, good))  # a page with other songs never shares saved ratings
    (out / "chord_sheets.md").write_text("\n".join(md))
    (out / "answer_key.json").write_text(json.dumps(dict(test=test, **key), indent=1))
    f = out / "listening_test_3.html"
    f.write_text(PAGE.replace("TESTID", test).replace("DATA", json.dumps(page), 1))
    print(f, round(f.stat().st_size / 1e6, 1), "MB")


def read(text, key):
    """One listener: name, music, and {song: (ratings by version, known)} for the songs that count."""
    h = re.search(r"Listening test 3 (\S+) \| listener: (.*?) \| music: (\S+)", text)
    assert h and h[1] == key["test"], "not a result of this test"
    R, left = {}, []
    for m in re.finditer(r"Song (\d+): A(\S) B(\S) C(\S) \| heard A(\d+) B(\d+) C(\d+) \| know (\S+)", text):
        r, sec = m.groups()[1:4], [int(x) for x in m.groups()[4:7]]
        if "-" in r or min(sec) < MIN_SEC:
            left.append(int(m[1]))
        else:
            R[int(m[1])] = ({key[f"song{m[1]}_{L}"]: int(x) for L, x in zip("ABC", r)}, m[8] == "yes")
    return h[2].strip(), h[3], R, left


def compare(P, a, b, skip_known=False):
    """Average of a minus b with a 95% interval; listeners and songs are both redrawn."""
    D = np.full((len(P), N), np.nan)
    for i, (_, _, R, _) in enumerate(P):
        for n, (r, known) in R.items():
            if not (known and skip_known):
                D[i, n - 1] = r[a] - r[b]
    rng = np.random.default_rng(0)
    B = [D[np.ix_(rng.integers(len(P), size=len(P)), rng.integers(N, size=N))] for _ in range(10000)]
    B = [np.nanmean(x) for x in B if np.isfinite(x).any()]
    return float(np.nanmean(D)), *np.quantile(B, (.025, .975)).tolist()


def score(files):
    key = json.loads((OUT / "answer_key.json").read_text())
    P = [read(Path(f).read_text(), key) for f in files]
    assert len({p[0].lower() for p in P}) == len(P), "two files have the same listener name"
    for who, music, R, left in P:
        print(f"{who:12s} music {music:3s}", {v: round(float(np.mean([r[v] for r, _ in R.values()])), 2) for v in ("real", "safe", "new")} if R else "", "songs", len(R), "| left out", left)
    P = [p for p in P if p[0].lower() != "pasan" and p[2]]
    if not P:
        return print("no listeners besides Pasan yet")
    d = compare(P, "new", "safe")
    print(f"listeners {len(P)} | new minus safe {d[0]:+.2f} ({d[1]:+.2f} to {d[2]:+.2f}) | new is better by the rule:", len(P) >= 5 and d[1] > 0)
    for t, k in (("all songs", False), ("without known songs", True)):
        print(f"real minus new, {t}: {{:+.2f}} ({{:+.2f}} to {{:+.2f}})".format(*compare(P, "real", "new", k)))


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    candidates() if c == "candidates" else build([int(x) for x in a]) if c == "build" else score(a)
