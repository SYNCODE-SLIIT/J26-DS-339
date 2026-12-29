"""Blind page: model tunes against rule tunes on the owner's own read recordings. python tools/ideas_page.py -> results/ideas/listen.html (key in listen_key.json)"""
import json, random, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R.parent / "tune_helper"), str(R.parent / "component1")]
import numpy as np, soundfile as sf
from tune_helper import better as B
from component1.handover import _load, _to_rate
O = R / "results/ideas"; r = random.Random(11); Q = []
for i in ("026914682e8e4c09", "1de05e36b9014799"):
    x = _to_rate(*_load(R.parent / "tune_helper/recordings" / i / "input.wav")); G = {k: B.new_tunes(x, k, 4 if k == "rules" else 3, seed=len(Q)) for k in ("model", "rules")}; G["model"] += B.new_tunes(x, "model", 1, seed=77 + len(Q))
    for k in range(4):
        t = ["model", "rules"]; r.shuffle(t); n = len(Q) + 1; Q.append(dict(n=n, order=t, tunes={z: G[z][k]["tune"] for z in t})); [sf.write(O / f"{n}{'AB'[j]}.wav", G[z][k]["sound"], B.SR) for j, z in enumerate(t)]
r.shuffle(Q); (O / "listen_key.json").write_text(json.dumps(Q, indent=1))
H = (R / "results/idea_sound2/listen.html").read_text(encoding="utf-8"); css = H[H.index("<style>"): H.index("</style>")]
rows = "".join(f'<section><h2>Pair {i + 1}</h2><p><b>A</b></p><audio controls src="{q["n"]}A.wav"></audio><p><b>B</b></p><audio controls src="{q["n"]}B.wav"></audio><div class="yn" data-q="{i + 1}"><button data-v="A">A is better</button><button data-v="B">B is better</button><button data-v="same">About the same</button></div></section>' for i, q in enumerate(Q))
(O / "listen.html").write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Which tune is better?</title>{css}.yn{{grid-template-columns:1fr 1fr}}.yn button:last-child{{grid-column:1/-1}}</style><main><h1>Which tune do you like more?</h1><p>This is your own voice. The words are the same in A and B, only the tune is different. Think about the tune, not how clear the words are.</p>{rows}<h2>Your answers</h2><p id="left"></p><textarea id="out" rows="3" readonly aria-label="Your answers"></textarea><button id="copy" style="width:100%">Copy my answers</button></main>' + H[H.index("<script>"):].replace("idea_sound_2", "ideas_1"), encoding="utf-8")
for q in Q: print(q["n"], q["order"], {k: v[:14] for k, v in q["tunes"].items()}, round(sf.info(O / f"{q['n']}A.wav").duration, 1))
