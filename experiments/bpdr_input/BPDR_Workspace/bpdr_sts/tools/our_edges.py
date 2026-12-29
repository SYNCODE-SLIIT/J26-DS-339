"""Our finder's note edges for the three test groups (before any note is dropped). python tools/our_edges.py GAME_DIR"""
from race_key import *
import race_finder as RF, train_reader as TR
G = Path(sys.argv[1]); torch.set_num_threads(4); Ms = []
for p in sorted(OUT.glob("finder_?.pt")): d = torch.load(p, weights_only=True); M = H.HumReader(); M.load_state_dict(d["state"]); Ms.append((M.eval(), d["cut"]))
cut = float(np.mean([c for _, c in Ms])); Hd = heard(); Q = {str(G / "build" / f"{k}.wav"): Hd[k]["x"] for k in {json.loads(p.read_text())["q"] for p in (OUT / "parts2").glob("*.json")}}; Q.update({str(G / "voc" / f"vocadito_{n}.wav"): RF.clip(n)["x"] for n in RF.HELD}); Q.update({str(G / "hum" / f"{k}.wav"): TR.load(k)["x"] for k in RD.ready("dev")}); E = {}
for p, x in Q.items():
    if not Path(p).is_file(): continue
    with torch.no_grad(): z = np.mean([torch.sigmoid(M(torch.from_numpy(np.asarray(x, np.float32))[None]))[0].numpy() for M, _ in Ms], 0)
    E[p] = [[float(a), float(b)] for a, b in H.to_notes(z[:, 0], z[:, 1], cut)]
(G / "edges.json").write_text(json.dumps(E)); print(len(E), "recordings", sum(map(len, E.values())), "notes")
