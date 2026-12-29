"""Our note edges with GAME's pitch, against both alone. python tools/mix_compare.py GAME_DIR  (needs pitch.json from game_pitch.py)"""
import sys; G_ = sys.argv[1]
src = open(__file__.replace("mix_compare", "game_compare"), encoding="utf8").read().replace("\nmain(Path(sys.argv[1]))", ""); exec(compile(src, "game_compare", "exec"))
PJ = json.loads((Path(G_) / "pitch.json").read_text())
def mixed(g, h, fill):
    """fill: a note for which GAME hears nothing keeps our own pitch"""
    q = Path(g); w = q.parent.name.replace("out_", ""); k = next(x for x in PJ if Path(x).stem == q.stem and Path(x).parent.name == w); out = []
    own = {(round(n["on"], 4), round(n["off"], 4)): n for n in H.with_pitch([[a, b] for a, b, _ in PJ[k]], h["t"], h["f"], h["v"], h["e"])} if fill else {}
    for a, b, m in PJ[k]:
        if m is None:
            if (round(a, 4), round(b, 4)) in own: out.append(own[round(a, 4), round(b, 4)])
            continue
        i, j = np.searchsorted(h["t"], [a, b]); out.append(dict(on=a, off=b, cents=100 * (m - 69), db=float(np.max(h["e"][i:max(j, i + 1)])) if i < len(h["e"]) else -60.))
    return out
s2 = src.replace('"GAME edges, our pitch": lambda h, g: starts(read(g, h), h)}', '"our edges, GAME pitch": lambda h, g: mixed(g, h, False), "same, gaps filled": lambda h, g: mixed(g, h, True)}'); assert s2 != src
exec(compile(s2, "mix", "exec")); main(Path(G_))
