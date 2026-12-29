"""Panel slides and the explanation document for Component 1, version 2.4. python tools/build_panel.py, then tools/make_panel_pdfs.ps1
Scores of the tests on new people are read from results/imitation; hum scores are from results/version2 and version23 (python ../paper/make_fig_tests.py prints them). The deck of 24 December is in archive_2026-12-29_before_2.4_slides."""
import base64, json, re
from pathlib import Path
R = Path(__file__).resolve().parents[1]; DOC = R.parent / "documentation"
fin, last = ((R / f"results/imitation/{n}_score.txt").read_text(encoding="utf8") for n in ("final", "last"))
def row(name): m = re.search(rf"^{re.escape(name)}\s+([\d.]+)\s+([\d.]+) \|", fin, re.M); return float(m[2]), float(m[1])            # sung, played
F5 = {k: row(k) for k in ("untouched", "1.2.0", "2.0", "2.3", "2.4", "2.0, silence first", "plain gate", "plain gate, then 2.0")}
LS, LM = (eval(re.search(rf"^{k} (\{{.*\}})", last, re.M)[1]) for k in ("sung", "meant"))
T3, T4 = dict(raw=47.2, s1=53.2, s12=62.3), dict(raw=48.7, s1=55.0, s12=63.2, all=67.9)
EX = json.loads((R / "results/panel_2_4/example.json").read_text())["hum"]

def bars(rows, top=100., unit=""):
    return '<div class="bars">' + "".join(f'<div class="r{" hi" if hi else ""}"><span>{l}</span><div class="t"><i class="b" style="width:{100 * v / top:.2f}%"></i></div><b>{v:.1f}{unit}</b></div>' for l, v, hi in rows) + "</div>"
two = lambda a, b: f'<div class="two"><div>{a}</div><div>{b}</div></div>'
def table(head, rows, c="", hi=()): return f'<table class="{c}"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>" + "".join(f'<tr{" class=hi" if i in hi else ""}>' + "".join(f"<td>{q}</td>" for q in r) + "</tr>" for i, r in enumerate(rows)) + "</table>"
def roll(w=1000, h=300):
    """the worked example: what we heard, and what the next part read before and after. A real practice hum"""
    N = EX["ours"]; lo, hi = min(n[2] for n in N) - 2, max(n[2] for n in N) + 2; L, T, B = 172, 8, 26; ph = (h - B - T - 24) / 3; s = f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Notes in the practice hum: our notes, the notes read from the raw recording, and the notes read from accepted.wav">'
    X = lambda t: L + t / 10 * (w - L - 10); starts = [n[0] for n in N]
    for j, (name, key, sub) in enumerate((("Our inside notes", "ours", f"{len(N)} notes"), ("Read from the raw", "before", f"{EX['ok'][0]} of {len(N)} match"), ("Read from accepted.wav", "after", f"{EX['ok'][1]} of {len(N)} match"))):
        y0 = T + j * (ph + 12); Y = lambda p: y0 + ph - 7 - (p - lo) / (hi - lo) * (ph - 9)
        s += f'<rect x="{L}" y="{y0}" width="{w - L - 10}" height="{ph}" fill="#fff" stroke="#dcdfe3"/><text x="0" y="{y0 + ph / 2 - 3}" font-size="13" font-weight="650" fill="#16181d">{name}</text><text x="0" y="{y0 + ph / 2 + 15}" font-size="13" fill="#5b6068">{sub}</text>'
        s += "".join(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{y0}" y2="{y0 + ph}" stroke="#e3e6ea"/>' for t in starts)
        for a, d, p in EX[key]:
            good = key == "ours" or any(abs(a - n[0]) <= .05 and abs(p - n[2]) <= .8 for n in N)
            if lo - 1 <= p <= hi + 1: s += f'<rect x="{X(a):.1f}" y="{Y(round(p)):.1f}" width="{max(3, X(a + d) - X(a) - 1.5):.1f}" height="6" rx="2" fill="{"#1f6fd6" if good else "#d08a2e"}"/>'
    return s + "".join(f'<text x="{X(t)}" y="{h - 6}" font-size="12" text-anchor="middle" fill="#5b6068">{t} s</text>' for t in range(0, 10, 2)) + "</svg>"
snd = lambda n, l: f'<label>{l}<audio controls preload="metadata" src="data:audio/mpeg;base64,{base64.b64encode((R / f"results/panel_2_4/hum_{n}.mp3").read_bytes()).decode()}"></audio></label>'
USE = [("Component 1 as a whole (2.4)", '<span class="good">Useful. Keep it</span>', "New people: about 50 untouched, about 70 with it"),
 ("Silent pauses", '<span class="good">Useful</span>', "Most of the gain on new people. A known, simple step"),
 ("Asking the reader, then small edits", '<span class="good">Useful</span>', "Hums +15.1 in one test. On new people only +2.7 over a plain volume gate"),
 ("Note finder (our small network)", '<span class="good">Useful</span>', "Needed: it tells the method where the notes are"),
 ("Note chooser (our Transformer)", '<span class="mid">Not proven</span>', "+4.7 on one hum data set. No gain on 20 new people. Harms singing, so it is off there"),
 ("Talking check", '<span class="bad">Weak</span>', "20 clips of people reading: none sent back, the page asked 2 for a full hum"),
 ("Second pitch tool for noise", '<span class="bad">Failed</span>', "Switched off")]
CHECKED = table(("Check", "Result"), (
 ("Component tests", "30 of 30 passed"),
 ("Page tests", "26 of 26 passed, with a pretend microphone in a real browser. Three failed at first only because two test sounds were missing on disk"),
 ("Is this the version that was tested?", "Yes. The only change in the method files after the last check is that the same sound is not read twice"),
 ("Main hum scores, computed again from the saved outputs", "Same numbers"),
 ("Hand-over to Vishwa’s newest shared code (copy of <code>origin/main</code>)", "Works on a practice hum: the file was accepted and 16 notes were read"),
 ("The whole team demo with 2.4, from voice to chords", "12 of 12 clips finished every stage, and one clip was run on the demo page in a browser. The quality of the chords was not judged"),
 ("Without <code>pyworld</code>, as in the demo’s install list", "It runs, but no note is held steady. On one sung practice clip 11 of our 23 inside notes were matched, not 18. Only a warning said so. Our connector now stops with a clear message"),
 ("20 clips of singers reading a song text aloud (VocalSet, first 8 seconds)", "<b>Weak.</b> The component alone sent back none. The page asked for a full hum on 2, for one part on 5, and asked nothing on 13")))
S = []; add = lambda t, b, c="": S.append((c, t, b))
exec((Path(__file__).with_name("panel_slides.py")).read_text(encoding="utf8")); exec((Path(__file__).with_name("panel_document.py")).read_text(encoding="utf8"))
CSS = """:root{--bg:#fbfbfa;--ink:#16181d;--in2:#5b6068;--line:#dcdfe3;--tr:#e9ebee;--bar:#a4abb5;--ac:#1f6fd6;--soft:#eef4fc}*{box-sizing:border-box}html,body{height:100%}body{margin:0;background:var(--bg);color:var(--ink);font:clamp(16px,1.45vw,22px)/1.45 "Segoe UI",system-ui,sans-serif}
.s{display:none;min-height:100%;padding:4.2vw 6vw 74px;flex-direction:column;justify-content:center}.s.on{display:flex}h1{font-size:clamp(34px,5.2vw,84px);line-height:1.06;margin:0 0 .4em;max-width:15em;letter-spacing:-.02em;font-weight:650;text-wrap:balance}h2{font-size:clamp(26px,2.9vw,46px);line-height:1.14;margin:0 0 .8em;max-width:26em;font-weight:650;letter-spacing:-.01em;text-wrap:balance}h3{margin:0 0 .3em;font-size:1.05em}p{margin:.5em 0}.lead{font-size:1.22em;max-width:36em}.k{color:var(--ac);font-weight:600}.n{color:var(--in2);font-size:.8em;max-width:70em}ul,ol{margin:.3em 0;padding-left:1.2em}li{margin:.35em 0}a{color:var(--ac)}
.two{display:grid;grid-template-columns:1.1fr 1fr;gap:4vw;align-items:start}.three{display:grid;grid-template-columns:repeat(3,1fr);gap:3vw}.three>div{border-top:3px solid var(--line);padding-top:.7em}.three>div:first-child{border-color:var(--ac)}.box{background:var(--soft);border-radius:10px;padding:.8em 1.1em;margin-top:1em;font-size:.9em}
.bars{display:grid;gap:.75em}.r span{display:block;font-size:.88em}.r{display:grid;grid-template-columns:1fr 4.2em;column-gap:.8em;align-items:center}.r span{grid-column:1/3}.t{position:relative;height:1.35em;background:var(--tr);border-radius:4px}.b{position:absolute;inset:0 auto 0 0;background:var(--bar);border-radius:4px}.hi .b{background:var(--ac)}.hi span,.hi td{font-weight:650}.ci{position:absolute;top:50%;height:2px;margin-top:-1px;background:var(--ink)}.r b{font-variant-numeric:tabular-nums}
.clips{display:grid;grid-template-columns:repeat(3,1fr);gap:2vw}.clip{border:1px solid var(--line);border-radius:12px;padding:1em;background:#fff}.clip p{margin:.2em 0 .6em}.clip label{display:block;font-size:.85em;margin:.5em 0}audio{width:100%;height:38px;display:block}
.flow{display:grid;grid-template-columns:repeat(5,1fr);gap:26px;margin-bottom:1.2em}.flow>div{position:relative;border:1px solid var(--line);background:#fff;border-radius:10px;padding:.9em;font-size:.86em}.flow b{display:block;font-size:1.15em;margin-bottom:.3em}.flow .own{background:var(--soft);border-color:var(--ac)}.flow>div+div:before{content:"→";position:absolute;left:-23px;top:50%;transform:translateY(-50%);color:var(--in2)}
.rules{display:grid;grid-template-columns:1fr 1fr;gap:2vw;margin:1em 0}.rules>div{border-left:4px solid var(--ac);padding:.2em 1.1em}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:.55em .8em .55em 0;border-bottom:1px solid var(--line)}th{font-size:.8em;color:var(--in2)}.qa details{border-bottom:1px solid var(--line);padding:.6em 0;max-width:60em}summary{cursor:pointer;font-weight:600}
nav{position:fixed;bottom:0;left:0;right:0;display:flex;gap:10px;align-items:center;justify-content:flex-end;padding:10px 24px;background:var(--bg);border-top:1px solid var(--line);font-size:15px;color:var(--in2)}nav button{font:inherit;border:1px solid var(--line);background:#fff;color:var(--ink);border-radius:8px;padding:7px 16px;cursor:pointer}button:focus-visible,summary:focus-visible,a:focus-visible{outline:2px solid var(--ac);outline-offset:2px}
.good{color:#17663a;font-weight:650}.mid{color:#8a5a00;font-weight:650}.bad{color:#a4262c;font-weight:650}.small td,.small th{padding:.36em .8em .36em 0;font-size:.86em}.small th{font-size:.76em}.num td:not(:first-child),.num th:not(:first-child){text-align:right;font-variant-numeric:tabular-nums}
@media screen and (max-width:820px){.s{justify-content:flex-start;padding:28px 20px 90px}.two,.three,.clips,.rules,.flow{grid-template-columns:1fr}.flow>div+div:before{content:"↓";left:50%;top:-24px;transform:none}}@media print{@page{size:1280px 800px;margin:0}body{font-size:17px}.qa{font-size:.79em}.s{display:flex;height:800px;min-height:0;break-after:page;padding:40px 70px}nav{display:none}h2{font-size:34px}h1{font-size:64px}.b,.t,.box,.own,.ci{print-color-adjust:exact;-webkit-print-color-adjust:exact}}"""
JS = "const s=[...document.querySelectorAll('.s')],c=document.getElementById('c');let i=0;function go(n){i=Math.max(0,Math.min(s.length-1,n));document.querySelectorAll('audio').forEach(a=>a.pause());s.forEach((x,k)=>x.classList.toggle('on',k==i));c.textContent=(i+1)+' / '+s.length;history.replaceState(null,'','#'+(i+1));scrollTo(0,0)}p.onclick=()=>go(i-1);n.onclick=()=>go(i+1);addEventListener('keydown',e=>{if(e.target.closest('audio,summary'))return;if(['ArrowRight','PageDown'].includes(e.key))go(i+1);if(['ArrowLeft','PageUp'].includes(e.key))go(i-1)});addEventListener('hashchange',()=>go(+location.hash.slice(1)-1||0));document.querySelectorAll('audio').forEach(a=>a.onplay=()=>document.querySelectorAll('audio').forEach(b=>b!=a&&b.pause()));addEventListener('beforeprint',()=>document.querySelectorAll('details').forEach(d=>d.open=true));go(+location.hash.slice(1)-1||0)"
html = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Component 1: research panel</title><link rel="icon" href="data:,"><style>{CSS}</style></head><body>' + "".join(f'<section class="s {c}">{f"<h2>{t}</h2>" if t else ""}{b}</section>' for c, t, b in S) + f'<nav><span id="c"></span><button id="p">Back</button><button id="n">Next</button></nav><script>{JS}</script></body></html>'
(R / "Component1_Panel_Slides.html").write_text(html, encoding="utf8"); (DOC / "Component1_Explained.html").write_text(document(), encoding="utf8"); print(len(S), "slides", F5, LS, LM)
